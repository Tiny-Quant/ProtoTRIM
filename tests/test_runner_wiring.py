"""Step 9A.1: fast integration checks for the archived ProtoTRIM2 runner.

These tests do not train a model. They check the public runner entry points,
run identity, atomic failure handling, and the archived artifact contract.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from prototrim2.config import OutputsConfig, load_config
from prototrim2.outputs import ProtoTRIM2Run, run_id
from prototrim2 import runner

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "references" / "ba2motifs" / "config.yaml"


def _isolated_config(tmp_path: Path):
    assert CONFIG_PATH.is_file(), f"missing {CONFIG_PATH}"
    original = load_config(CONFIG_PATH)
    return replace(original, outputs=OutputsConfig(root=str(tmp_path / "runs")))


def test_runner_entry_points_are_available():
    assert callable(runner.run_experiment)
    assert callable(runner.run_and_save)
    assert callable(runner.write_run_reporting)


def test_run_identity_is_stable_for_same_config_and_source(tmp_path):
    config = _isolated_config(tmp_path)
    assert run_id(config) == run_id(config)
    assert len(run_id(config)) == 16


def test_run_failure_does_not_create_successful_directory(monkeypatch, tmp_path):
    """The runner preserves a diagnostic directory if training fails."""
    config = _isolated_config(tmp_path)
    expected_id = run_id(config)
    sentinel = "9A runner failure sentinel: no training should execute"

    def fail_without_training(*args, **kwargs):
        raise RuntimeError(sentinel)

    monkeypatch.setattr(runner, "run_experiment", fail_without_training)
    with pytest.raises(RuntimeError, match="9A runner failure sentinel"):
        runner.run_and_save(config, progress=False, cpu_threads=1)

    root = Path(config.outputs.root) / config.dataset.name
    assert not (root / expected_id).exists()
    failed_dir = root / f"{expected_id}.incomplete.diagnostics"
    failed_marker = root / f"{expected_id}.failure"
    assert failed_dir.is_dir()
    assert (failed_dir / "config.yaml").is_file()
    assert failed_marker.is_file()
    message = json.loads(failed_marker.read_text(encoding="utf-8"))
    assert message["run_id"] == expected_id
    assert sentinel in message["message"]


def test_output_contract_requires_evaluation_and_reporting():
    """The source's atomic writer protects the expected output inventory."""
    required = set(ProtoTRIM2Run.REQUIRED_BEFORE_FINALIZE)
    assert {
        "config.yaml",
        "checkpoint.pt",
        "prototype_bank.json",
        "training_history.json",
        "stage_panels.json",
        "final_panel.json",
        "evaluation.json",
        "split_ids.json",
        "metrics.json",
        "dataset.json",
        "extras/example_records.json",
        "extras/diagnostics.json",
    } <= required
