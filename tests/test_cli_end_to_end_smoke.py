"""Permanent CLI regression smoke test.

Genuinely executes the installed ``prototrim2 run`` entry point on a small,
fixed, class-balanced BA-2Motifs subset
(``tests/fixtures/ba2motifs_smoke_split.json``) through all three training
stages (FF, MF, MM), one epoch and one optimizer update each, with reporting
enabled.

It verifies the end-to-end contract only: successful completion, the atomic
artifact inventory, representative figures, exported rationale bundles, finite
applicable objective/prediction values and a valid stage history. It makes no
numerical-parity or prediction-accuracy claims; those belong to the unit and
frozen-checkpoint tests.

Limitations: requires the pinned BA-2Motifs artifact under ``data/`` and the
installed console script. Wall time is dominated by importing torch and
torch-geometric in the CLI subprocess, not by the experiment itself.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "references" / "ba2motifs" / "config.yaml"
DATA = ROOT / "data" / "ba2motifs" / "BA_2Motifs.pkl"
SPLIT_FIXTURE = ROOT / "tests" / "fixtures" / "ba2motifs_smoke_split.json"

STAGE_IDS = ["ff", "mf", "mm"]


def _read_json(path: Path):
    assert path.is_file(), f"Missing artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _non_finite_floats(payload, path: str = ""):
    """Yield ``(path, value)`` for every non-finite float in a nested payload."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            yield from _non_finite_floats(value, f"{path}.{key}" if path else str(key))
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            yield from _non_finite_floats(value, f"{path}[{index}]")
    elif isinstance(payload, float) and not math.isfinite(payload):
        yield path, payload


def test_cli_end_to_end_ff_mf_mm(tmp_path):
    """Execute the actual installed CLI; no monkeypatching of training/reporting."""
    assert REFERENCE.is_file(), f"Reference configuration not found: {REFERENCE}"
    assert DATA.is_file(), f"BA-2Motifs input not found: {DATA}"
    assert SPLIT_FIXTURE.is_file(), f"Split fixture not found: {SPLIT_FIXTURE}"
    split = _read_json(SPLIT_FIXTURE)
    train_ids, validation_ids, test_ids = (
        split["train"], split["validation"], split["test"]
    )

    config = yaml.safe_load(REFERENCE.read_text(encoding="utf-8"))
    assert [stage["stage_id"] for stage in config["training"]["stages"]] == STAGE_IDS

    # One epoch and exactly one optimizer update per stage. The subset split is
    # supplied through --split, so dataset loading stays untouched.
    config["training"].update(
        epochs=len(STAGE_IDS),
        iterations_per_epoch=1,
        batch_size=8,
        eval_batch_size=8,
        device="cpu",
    )
    for stage in config["training"]["stages"]:
        stage["epochs"] = 1

    # Two randomly selected prototypes per class, no prototype refresh.
    prototypes = config["model"]["prototypes"]
    prototypes["k_per_class"] = 2
    prototypes["selection"].update(
        strategy="random", refresh_at=[], refresh_after_best=[]
    )

    config["run"].update(purpose="compute_smoke", a0_diagnostics=False)
    config["reporting"]["enabled"] = True
    outputs_root = tmp_path / "runs"
    config["outputs"]["root"] = str(outputs_root)

    config_file = tmp_path / "smoke.yaml"
    config_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    # Use the installed entry point, exactly as in the README quick start.
    executable = Path(sys.executable).parent / "prototrim2"
    assert executable.is_file(), (
        f"CLI not installed at {executable}; run `uv sync` in the repository"
    )
    command = [
        str(executable), "run", "--config", str(config_file),
        "--split", str(SPLIT_FIXTURE),
        "--cpu-threads", "1", "--no-progress",
    ]
    started = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=ROOT,  # BA-2Motifs data paths in the reference YAML are relative.
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=900,
    )
    elapsed = time.perf_counter() - started
    assert process.returncode == 0, (
        "The real CLI smoke run failed:\n"
        + " ".join(command)
        + "\n\n"
        + process.stdout[-16000:]
    )

    dataset_root = outputs_root / "ba2motifs"
    finished = [
        path for path in dataset_root.iterdir()
        if path.is_dir() and not path.name.endswith(".incomplete")
    ]
    assert len(finished) == 1, f"Expected one finalized run in {dataset_root}: {finished}"
    run_dir = finished[0]
    assert not (dataset_root / f"{run_dir.name}.incomplete").exists()

    # Core atomic artifact contract.
    required = (
        "config.yaml",
        "checkpoint.pt",
        "prototype_bank.json",
        "training_history.json",
        "evaluation.json",
        "split_ids.json",
        "stage_panels.json",
        "final_panel.json",
        "mask_summary.json",
        "dataset.json",
        "metrics.json",
        "extras/diagnostics.json",
        "extras/example_records.json",
        "extras/selection_geometry.json",
        "extras/architecture_events.json",
        "extras/timing.json",
        "run_manifest.json",
        "summary.json",
        "extras/examples/selection.json",
        "extras/reporting_manifest.json",
    )
    for name in required:
        path = run_dir / name
        assert path.is_file() and path.stat().st_size > 0, f"Missing/empty: {path}"

    manifest = _read_json(run_dir / "run_manifest.json")
    assert manifest["status"] == "complete"
    assert manifest["dataset"] == "ba2motifs"
    assert manifest["stage_sequence"] == STAGE_IDS
    assert manifest["reporting"]["enabled"] is True

    # The explicit subset split was honored exactly.
    split_payload = _read_json(run_dir / "split_ids.json")
    assert split_payload["counts"] == {
        "train": len(train_ids),
        "validation": len(validation_ids),
        "test": len(test_ids),
    }
    assert sorted(split_payload["train"]) == sorted(train_ids)
    assert sorted(split_payload["validation"]) == sorted(validation_ids)
    assert sorted(split_payload["test"]) == sorted(test_ids)

    # Two random prototypes per class, drawn from training graphs, no refresh.
    bank = _read_json(run_dir / "prototype_bank.json")
    assert bank["k_per_class"] == 2
    assert bank["algorithm"] == "random"
    assert len(bank["slots"]) == 4
    for class_index in (0, 1):
        slots = [slot for slot in bank["slots"] if slot["class_index"] == class_index]
        assert len(slots) == 2
        assert all(slot["parent_graph_id"] in train_ids for slot in slots)
    assert {event["event_type"] for event in bank["history"]} == {"initial_random"}

    # One epoch per stage, in order, with finite objective/prediction values.
    history = _read_json(run_dir / "training_history.json")
    assert len(history) == 3, f"Expected one epoch per stage, got {len(history)}"
    assert [row["stage"] for row in history] == STAGE_IDS
    assert [row["epoch"] for row in history] == [1, 1, 1]
    for row in history:
        assert math.isfinite(row["train_loss"]), row["train_loss"]
        assert math.isfinite(row["validation_ce"]), row["validation_ce"]
        balanced = row["validation_balanced_accuracy"]
        assert math.isfinite(balanced) and 0.0 <= balanced <= 1.0, balanced
        assert row["training_seconds"] >= 0.0
        for name, value in (row.get("training_loss_components") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                assert math.isfinite(value), f"non-finite loss component {name}: {value}"
        assert not list(_non_finite_floats(row)), (
            f"Non-finite values in history row {row['stage']}: "
            f"{list(_non_finite_floats(row))[:5]}"
        )

    stage_panels = _read_json(run_dir / "stage_panels.json")
    assert set(stage_panels) == set(STAGE_IDS)

    evaluation = _read_json(run_dir / "evaluation.json")
    for key in ("accuracy", "balanced_accuracy", "ce"):
        value = evaluation.get(key)
        if value is not None:
            assert math.isfinite(value), f"non-finite evaluation {key}: {value}"

    metrics = _read_json(run_dir / "metrics.json")
    assert "headline" in metrics
    assert not list(_non_finite_floats(metrics["headline"])), (
        f"Non-finite headline metrics: {list(_non_finite_floats(metrics['headline']))[:5]}"
    )

    records = _read_json(run_dir / "extras/example_records.json")
    assert records["examples"], "Evaluation produced no example records"

    # Figures were genuinely rendered, not just listed in a manifest.
    for name in (
        "figures/training.png",
        "figures/stage_panel.png",
        "figures/prototypes/gallery.png",
        "figures/gt_overlay.png",
    ):
        path = run_dir / name
        assert path.is_file() and path.stat().st_size > 100, f"Missing/empty: {path}"
    example_figures = sorted((run_dir / "figures").glob("example_*.png"))
    assert example_figures, "No per-example figures were rendered"

    # Exported rationale bundles: JSON metadata plus its NPZ payload.
    bundles = sorted((run_dir / "extras/examples").glob("example_*.json"))
    assert bundles, "No explanation JSON bundles were exported"
    for bundle_path in bundles:
        payload = _read_json(bundle_path)
        assert payload["schema_version"] == "prototrim2.example.v2"
        assert payload["graph_id"] in test_ids
        assert payload["roles"] and payload["truth"]
        npz_path = bundle_path.with_suffix(".npz")
        assert npz_path.is_file() and npz_path.stat().st_size > 0, f"No NPZ for {bundle_path}"

    report = _read_json(run_dir / "extras/reporting_manifest.json")
    assert report["reporting_source"] == "train"
    assert report["status"] == "complete"
    for entry in ("training_figure", "stage_panel_figure", "prototype_gallery"):
        assert report["reports"][entry]["status"] == "available", entry

    timing = _read_json(run_dir / "extras/timing.json")
    print(f"\nSmoke run: {run_dir}")
    print(f"Wall time: {elapsed:.1f}s (experiment: {timing['experiment_seconds']:.1f}s, "
          f"artifacts/reporting: {timing['artifact_write_seconds']:.1f}s)")
    print(f"Stages: {[row['stage'] for row in history]}")
    print(f"Exported explanations: {len(bundles)}")
