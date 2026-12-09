"""Step 9C: genuinely train, evaluate, report, and finalize via the installed CLI.

This is a *smoke test*, not historical numerical parity. It runs FF/MF/MM
for one epoch and two minibatches each, with reporting enabled.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "references" / "ba2motifs" / "config.yaml"
DATA = ROOT / "data" / "ba2motifs" / "BA_2Motifs.pkl"


def _read_json(path: Path):
    assert path.is_file(), f"Missing artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_cli_end_to_end_ff_mf_mm(tmp_path):
    """Execute the actual installed CLI; no monkeypatching of training/reporting."""
    assert REFERENCE.is_file(), f"Reference configuration not found: {REFERENCE}"
    assert DATA.is_file(), f"BA-2Motifs input not found: {DATA}"

    config = yaml.safe_load(REFERENCE.read_text(encoding="utf-8"))
    assert [stage["stage_id"] for stage in config["training"]["stages"]] == [
        "ff", "mf", "mm"
    ]

    # Keep the real model and all three training states, but make this a
    # low-cost integration test, not a 350-epoch reference reproduction.
    config["training"].update(
        epochs=3,
        iterations_per_epoch=2,
        batch_size=8,
        eval_batch_size=64,
        device="cpu",
    )
    for stage in config["training"]["stages"]:
        stage["epochs"] = 1

    # Avoid the expensive encoded K-medoids refresh in the smoke test.
    # Do not modify stage masks, loss coefficients, or trainability.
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
        "--cpu-threads", "1", "--no-progress",
    ]
    process = subprocess.run(
        command,
        cwd=ROOT,  # BA-2Motifs data paths in the reference YAML are relative.
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=1800,
    )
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
    assert manifest["stage_sequence"] == ["ff", "mf", "mm"]
    assert manifest["reporting"]["enabled"] is True

    history = _read_json(run_dir / "training_history.json")
    assert len(history) == 3, f"Expected one epoch per stage, got {len(history)}"
    assert [row["stage"] for row in history] == ["ff", "mf", "mm"]

    stage_panels = _read_json(run_dir / "stage_panels.json")
    assert set(stage_panels) == {"ff", "mf", "mm"}
    records = _read_json(run_dir / "extras/example_records.json")
    assert records["examples"], "Evaluation produced no example records"
    metrics = _read_json(run_dir / "metrics.json")
    assert "headline" in metrics

    # Ensure figures were genuinely rendered, not just listed in a manifest.
    for name in (
        "figures/training.png",
        "figures/stage_panel.png",
        "figures/prototypes/gallery.png",
    ):
        path = run_dir / name
        assert path.is_file() and path.stat().st_size > 100, f"Missing/empty: {path}"

    bundles = sorted((run_dir / "extras/examples").glob("example_*.json"))
    assert bundles, "No explanation JSON bundles were exported"
    for bundle in bundles:
        assert bundle.with_suffix(".npz").is_file(), f"No NPZ for {bundle}"

    report = _read_json(run_dir / "extras/reporting_manifest.json")
    assert report["reporting_source"] == "train"
    print(f"\nCompleted smoke run: {run_dir}")
    print(f"Stages: {[row['stage'] for row in history]}")
    print(f"Exported explanations: {len(bundles)}")
