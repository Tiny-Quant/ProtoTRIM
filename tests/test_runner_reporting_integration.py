"""Step 9A.2: atomic runner -> reporting integration, WITHOUT model training.

The test uses verified BA-2Motifs records and saved results to stand in for
``run_experiment``.  It exercises the real ``run_and_save`` orchestration,
artifact writers, reporting exporter, manifest validation and finalization.

This is NOT a training, inference or historical-checkpoint numerical parity test.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from prototrim2 import runner
from prototrim2.config import OutputsConfig, ReportingConfig, load_config
from prototrim2.identity import SplitSpec, experiment_signature
from prototrim2.config import config_to_dict
from prototrim2.datasets import load_dataset
from prototrim2.outputs import ProtoTRIM2Run, run_id
from prototrim2.records import records_from_payload
from prototrim2.reporting.manifest import validate_reporting_manifest
from prototrim2.selection import restore_bank

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "references" / "ba2motifs"
INPUTS = REF / "reporting_inputs"


def _read_json(path: Path):
    assert path.is_file(), f"missing reference input: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _config(tmp_path: Path):
    reference = load_config(REF / "config.yaml")
    return replace(
        reference,
        outputs=OutputsConfig(root=str(tmp_path / "runs")),
        reporting=ReportingConfig(enabled=True),
        # A0 was verified independently; the frozen-result stub has no new
        # A0 training diagnostics, so disable that optional branch here.
        run=replace(reference.run, a0_diagnostics=False),
    )


def _frozen_result(config):
    """Assemble the real runner's output interface from archived fixtures."""
    bundle = load_dataset(config)
    split = SplitSpec.from_payload(_read_json(REF / "split_ids.json"))
    assert split.split_id == _read_json(REF / "split_ids.json")["split_id"]
    candidates_by_id = {item.graph_id: item for item in bundle.examples}
    split.validate_against(set(candidates_by_id))

    # Fresh run IDs depend on the reconstructed source tree. Never silently
    # publish archival records with an inconsistent run identifier.
    new_run_id = run_id(config)
    records = replace(
        records_from_payload(_read_json(REF / "example_records.json")),
        run_id=new_run_id,
    )
    assert records.split_id == split.split_id
    assert {record.graph_id for record in records.examples} == set(split.test)

    bank_payload = _read_json(REF / "prototype_bank.json")
    bank = restore_bank(bundle.examples, bank_payload)
    model = SimpleNamespace(
        device=torch.device("cpu"),
        bank=bank,
        k_per_class=bank.k_per_class,
        is_node_task=False,
        get_bank_payload=lambda: bank_payload,
    )

    stage_panels = _read_json(INPUTS / "stage_panels.json")
    last_stage = config.training.stages[-1].stage_id
    selected_epoch = int(stage_panels[last_stage]["best_epoch"])
    metrics = _read_json(REF / "metrics.json")
    metrics.update(
        run_id=new_run_id,
        experiment_signature=experiment_signature(config_to_dict(config)),
    )
    evaluation = {
        **runner.prediction_metrics_from_records(records),
        **runner.per_class_metrics_from_records(records),
    }
    return {
        "run_kind": "prototrim",
        "experiment_signature": experiment_signature(config_to_dict(config)),
        "model": model,
        "bundle": bundle,
        "num_classes": bundle.num_classes,
        "split": split,
        "train_candidates": [candidates_by_id[key] for key in split.train],
        "validation_candidates": [candidates_by_id[key] for key in split.validation],
        "test_candidates": [candidates_by_id[key] for key in split.test],
        "history": _read_json(INPUTS / "training_history.json"),
        "stage_panels": stage_panels,
        "final_panel": _read_json(INPUTS / "final_panel.json"),
        "stages": [SimpleNamespace(best_epoch=selected_epoch)],
        "state": torch.load(REF / "checkpoint.pt", map_location="cpu", weights_only=False),
        "bank": bank_payload,
        "evaluation": evaluation,
        "diagnostics": _read_json(INPUTS / "extras" / "diagnostics.json"),
        "records": records,
        "metrics": metrics,
        "wall_seconds": 0.0,  # Archived result replay; not a new training time.
        "timing": {},
        "selection_geometry": {},
        "architecture_events": [],
    }


def _patch_experiment(monkeypatch, config, result):
    calls = []

    def frozen_run(actual_config, **kwargs):
        assert actual_config is config
        assert kwargs["run_identifier"] == run_id(config)
        staging = Path(kwargs["artifact_directory"])
        assert staging.name.endswith(".incomplete")
        assert staging.is_dir()
        calls.append(kwargs)
        return result

    monkeypatch.setattr(runner, "run_experiment", frozen_run)
    return calls


def test_runner_finalizes_complete_reporting_from_frozen_result(tmp_path, monkeypatch):
    """Run the REAL writer and reporter; replace only the expensive training."""
    monkeypatch.chdir(ROOT)  # Dataset input paths in archived configs are relative.
    config = _config(tmp_path)
    frozen = _frozen_result(config)
    calls = _patch_experiment(monkeypatch, config, frozen)

    # Assert the runner passes the same canonical records, not another model
    # traversal or a separately generated set of predictions, to reporting.
    real_reporting = runner.write_run_reporting
    reported_records = []

    def capture_reporting(*args, **kwargs):
        reported_records.append(kwargs["records"])
        return real_reporting(*args, **kwargs)

    monkeypatch.setattr(runner, "write_run_reporting", capture_reporting)
    output_dir = runner.run_and_save(config, progress=False, cpu_threads=1)

    assert len(calls) == 1
    assert len(reported_records) == 1
    assert reported_records[0] is frozen["records"]
    assert output_dir == Path(config.outputs.root) / config.dataset.name / run_id(config)
    assert output_dir.is_dir()
    assert not output_dir.with_name(output_dir.name + ".incomplete").exists()

    required = set(ProtoTRIM2Run.REQUIRED_BEFORE_FINALIZE)
    assert all((output_dir / name).is_file() for name in required)
    for name in ("summary.json", "run_manifest.json", "extras/reporting_manifest.json"):
        assert (output_dir / name).is_file()

    report = _read_json(output_dir / "extras/reporting_manifest.json")
    validate_reporting_manifest(report, root=output_dir)
    assert report["run_id"] == run_id(config)
    assert report["reporting_source"] == "train"
    assert report["status"] == "complete"
    assert report["reports"]["training_figure"]["status"] == "available"
    assert report["reports"]["prototype_gallery"]["status"] == "available"

    selection = _read_json(output_dir / "extras/examples/selection.json")
    assert len(selection["selections"]) == 4
    assert len(list((output_dir / "extras/examples").glob("example_*.json"))) == 4
    assert len(list((output_dir / "extras/examples").glob("example_*.npz"))) == 4
    assert len(list((output_dir / "figures").rglob("*.png"))) == 9

    summary = _read_json(output_dir / "summary.json")
    manifest = _read_json(output_dir / "run_manifest.json")
    saved_records = _read_json(output_dir / "extras/example_records.json")
    assert summary["status"] == manifest["status"] == "complete"
    assert summary["run_id"] == manifest["run_id"] == saved_records["run_id"] == run_id(config)
    assert manifest["test_evaluations"] == 1
    assert manifest["split_id"] == frozen["split"].split_id
    assert manifest["reporting"]["enabled"] is True
    assert summary["reporting"]["enabled"] is True


def test_reporting_failure_cannot_finalize_run(tmp_path, monkeypatch):
    """If reporting fails, no successful complete run may appear."""
    monkeypatch.chdir(ROOT)
    config = _config(tmp_path)
    frozen = _frozen_result(config)
    _patch_experiment(monkeypatch, config, frozen)
    sentinel = "9A.2 intentionally failed reporting"

    def fail_reporting(*args, **kwargs):
        raise RuntimeError(sentinel)

    monkeypatch.setattr(runner, "write_run_reporting", fail_reporting)
    with pytest.raises(RuntimeError, match="9A.2 intentionally failed reporting"):
        runner.run_and_save(config, progress=False, cpu_threads=1)

    dataset_root = Path(config.outputs.root) / config.dataset.name
    identifier = run_id(config)
    assert not (dataset_root / identifier).exists()
    failure = dataset_root / f"{identifier}.failure"
    assert failure.is_file()
    assert sentinel in _read_json(failure)["message"]
    assert (dataset_root / f"{identifier}.incomplete.diagnostics").is_dir()
