"""Step 6B: reproduce archived, generic metrics from canonical RunRecords.

No dataset loading, model forward pass or training is performed here.
Dataset-specific diagnostics are deliberately excluded from this step.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from prototrim2.metrics import build_metrics_payload
from prototrim2.metrics.prediction import accuracy, balanced_accuracy
from prototrim2.metrics.retention import structural_retention
from prototrim2.records import RoleRecord, records_from_payload

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("ba2motifs", "mutag", "spatial")


def assert_payload_equal(actual, expected, path="root"):
    """Compare structure and nonnumeric values exactly; numeric roundoff only."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_payload_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_payload_equal(a, e, f"{path}[{i}]")
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert actual == expected, path
    elif isinstance(expected, (int, float)):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), path
        if isinstance(expected, float) and math.isnan(expected):
            assert math.isnan(actual), path
        else:
            assert actual == pytest.approx(expected, abs=1e-8, rel=1e-8), path
    else:
        assert actual == expected, path


@pytest.mark.parametrize("dataset", DATASETS)
def test_generic_metrics_match_archived_run(dataset):
    """All generic headline and diagnostics fields match the frozen report."""
    ref = ROOT / "references" / dataset
    records = records_from_payload(json.loads((ref / "example_records.json").read_text()))
    expected = json.loads((ref / "metrics.json").read_text())

    actual = build_metrics_payload(
        records,
        supported=frozenset(expected["supported_metrics"]),
    )

    # Only the generic metrics are computed in this phase. The archived report
    # also has dataset-specific diagnostics and run-manifest metadata, which
    # require separate source modules and will be reproduced later.
    assert_payload_equal(actual["headline"], expected["headline"], "headline")
    assert_payload_equal(actual["diagnostics"], expected["diagnostics"], "diagnostics")

    # Verify run-level identity without relying on filenames alone.
    for name in (
        "schema_version", "run_id", "split_id", "experiment_signature",
        "training_seed", "dataset", "task", "partition", "state",
        "feature_state", "n_examples", "n_prototype_slots", "num_classes",
        "k_per_class", "supported_metrics",
    ):
        assert_payload_equal(actual[name], expected[name], name)


def test_accuracy_balanced_accuracy_by_hand():
    """Accuracy = 3/4; balanced accuracy = mean(1/2, 1) = 3/4."""
    # True labels: [0, 0, 1, 1]; predicted: [0, 1, 1, 1].
    rows = [
        SimpleNamespace(true_label=y, predicted_label=p)
        for y, p in zip([0, 0, 1, 1], [0, 1, 1, 1])
    ]
    records = SimpleNamespace(
        examples=rows,
        labels=np.array([0, 0, 1, 1]),
        predictions=np.array([0, 1, 1, 1]),
        num_classes=2,
    )
    assert accuracy(records).value == pytest.approx(0.75)
    assert balanced_accuracy(records).value == pytest.approx(0.75)


def test_structural_retention_by_hand():
    """Structural retention is a macro mean of per-graph selected-edge fractions."""
    def role(mask):
        return RoleRecord(
            role="instance",
            role_state="learned",
            feature_state="full",
            num_edges=len(mask),
            num_features=0,
            edge_hard=np.asarray(mask, dtype=bool),
        )

    rows = [SimpleNamespace(instance=role([1, 0])),
            SimpleNamespace(instance=role([1, 1, 0, 0]))]
    records = SimpleNamespace(examples=rows, prototypes=())
    # Fractions: 1/2 and 2/4. Mean = 1/2.
    assert structural_retention(records, "instance").value == pytest.approx(0.5)
