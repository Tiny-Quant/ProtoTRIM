"""Step 7B: regenerate one explanation bundle per dataset from frozen RunRecords.

Unlike tests for rendering archived bundles, these tests exercise the exporter.
They deliberately use no model forward pass: the reporter consumes previously
verified records and original dataset/prototype-parent information.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from prototrim2.config import load_config
from prototrim2.datasets import load_dataset
from prototrim2.records import records_from_payload
from prototrim2.reporting.bundle import load_example_bundle
from prototrim2.reporting.export import export_reporting_artifacts
from prototrim2.selection import restore_bank


ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "references"
DATASETS = ("ba2motifs", "mutag", "spatial")


def assert_json_equivalent(actual, expected, path="root"):
    """Compare JSON content, allowing only small roundoff in numeric fields."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_json_equivalent(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), path
        assert len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_json_equivalent(a, e, f"{path}[{i}]")
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert actual == expected, path
    elif isinstance(expected, (int, float)):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), path
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-5, err_msg=path)
    else:
        assert actual == expected, path


@pytest.mark.parametrize("dataset", DATASETS)
def test_export_bundle_from_frozen_records(dataset, tmp_path, monkeypatch):
    """Re-export selected original example without calling model.forward()."""
    monkeypatch.chdir(ROOT)  # Original BA-2Motifs config uses project-relative paths.
    ref = REF / dataset
    manifest = json.loads((REF / "reporting_bundle_manifest.json").read_text())
    original_meta, original_arrays = load_example_bundle(
        ref / "reporting_example.json", ref / "reporting_example.npz"
    )
    graph_id = original_meta["graph_id"]

    config = load_config(ref / "config.yaml")
    bundle = load_dataset(config)
    candidate_by_id = {item.graph_id: item for item in bundle.examples}
    assert graph_id in candidate_by_id

    original_records_payload = json.loads((ref / "example_records.json").read_text())
    records = records_from_payload(original_records_payload)
    assert graph_id in {r.graph_id for r in records.examples}

    bank_payload = json.loads((ref / "prototype_bank.json").read_text())
    bank = restore_bank(bundle.examples, bank_payload)
    # Exporter needs only the immutable prototype-bank interface.  It must not
    # invoke a model forward pass or regenerate the rationale masks.
    model = SimpleNamespace(
        bank=bank,
        k_per_class=bank.k_per_class,
        is_node_task=(bundle.task == "node_classification"),
        get_bank_payload=lambda: bank_payload,
    )

    selection_plan = {
        "entries": [{
            "status": "available",
            "graph_id": graph_id,
            "label": role,
        } for role in original_meta["selection_roles"]]
    }
    out = tmp_path / dataset
    result = export_reporting_artifacts(
        out,
        model,
        [candidate_by_id[graph_id]],
        dataset_name=original_meta["dataset"],
        bank=bank_payload,
        stage_id=original_meta["evaluated_stage"],
        checkpoint_epoch=original_meta["checkpoint"]["epoch"],
        split_name="test",
        run_id=original_meta["run_id"],
        truth_provider=bundle.truth_provider(),
        coordinates=bundle.coordinates or None,
        example_metadata=bundle.example_metadata or None,
        node_domains=bundle.node_domains or None,
        run_records=records,
        dataset_metadata=bundle.metadata,
        selection_plan=selection_plan,
    )
    assert result["status"] == "complete"
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in graph_id)
    meta, arrays = load_example_bundle(
        out / "extras" / "examples" / f"example_{safe}.json",
        out / "extras" / "examples" / f"example_{safe}.npz",
    )

    # Normalize integer-keyed dictionaries to their on-disk JSON representation.
    meta = json.loads(json.dumps(meta))
    assert_json_equivalent(meta, original_meta)
    assert arrays.keys() == original_arrays.keys()
    for name, expected in original_arrays.items():
        actual = arrays[name]
        assert actual.shape == expected.shape, name
        assert actual.dtype == expected.dtype, name
        if np.issubdtype(expected.dtype, np.inexact):
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-5, err_msg=name)
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=name)

    # An actual figure must be regenerated, not merely copied from the fixture.
    figure = out / "figures" / f"example_{safe}.png"
    assert figure.is_file() and figure.stat().st_size > 0
    assert manifest[dataset]["source_run"] == original_meta["run_id"]


def test_export_rejects_missing_records(tmp_path):
    """Reporting must not silently run a second model inference traversal."""
    with pytest.raises(ValueError, match="canonical RunRecords"):
        export_reporting_artifacts(
            tmp_path,
            model=None,
            evaluated_examples=[SimpleNamespace(graph_id="x", data=SimpleNamespace())],
            dataset_name="toy",
            bank=None,
            stage_id="final",
            checkpoint_epoch=1,
            split_name="test",
            run_id="toy",
            run_records=None,
        )
