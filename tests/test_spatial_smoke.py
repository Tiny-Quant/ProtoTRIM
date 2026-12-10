"""Spatial CLI integration smoke (node classification and gene selection).

Runs the installed CLI on the small deterministic Clean Spatial v4
configuration. It exercises target-centred ego graphs, structural rationale
masking, feature/gene selection, spatial diagnostics and spatial reporting.
This is a milestone regression test, not a per-change gate, and it makes no
accuracy claim.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.cli, pytest.mark.spatial]

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "spatial_smoke.yaml"


def _read_json(path: Path):
    assert path.is_file(), f"Missing artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_spatial_cli_smoke(tmp_path):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config["outputs"]["root"] = str(tmp_path / "runs")
    config_file = tmp_path / "spatial.yaml"
    config_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    executable = Path(sys.executable).parent / "prototrim2"
    assert executable.is_file()
    process = subprocess.run(
        [
            str(executable), "run", "--config", str(config_file),
            "--cpu-threads", "1", "--no-progress",
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=1800,
    )
    assert process.returncode == 0, process.stdout[-16000:]

    dataset_root = tmp_path / "runs" / "spatial_niche_v4_clean"
    finished = [
        path for path in dataset_root.iterdir()
        if path.is_dir() and not path.name.endswith(".incomplete")
    ]
    assert len(finished) == 1
    run_dir = finished[0]

    manifest = _read_json(run_dir / "run_manifest.json")
    assert manifest["status"] == "complete"
    assert manifest["dataset"] == "spatial_niche_v4_clean"
    assert manifest["stage_sequence"] == ["ff", "joint"]

    history = _read_json(run_dir / "training_history.json")
    assert [row["stage"] for row in history] == ["ff", "joint"]
    for row in history:
        assert math.isfinite(row["train_loss"])
        assert math.isfinite(row["validation_ce"])
        assert math.isfinite(row["validation_balanced_accuracy"])

    # Structural masking is active in the joint stage.
    masks = _read_json(run_dir / "mask_summary.json")
    assert set(masks) == {"FF", "MF", "FM", "MM"}
    assert masks["MM"]["instance_rho_p"] is not None
    assert masks["MM"]["prototype_rho_p"] is not None

    # Feature/gene selection is active for both roles and reported.
    metrics = _read_json(run_dir / "metrics.json")
    retention = metrics["headline"]["retention"]
    for role in ("instance", "prototype"):
        assert retention[role]["feature"]["value"] is not None, role
    assert metrics["headline"]["prototype_structure"]["usage_balance"]["n"] > 0

    # Spatial diagnostics and their metadata are produced.
    diagnostics = _read_json(run_dir / "extras/diagnostics.json")["dataset_specific"]
    assert "semantic_specialization" in diagnostics
    assert "clean_relation_recovery" in diagnostics
    assert diagnostics["clean_relation_recovery"]["roles"]

    # Spatial reporting artifacts.
    report = _read_json(run_dir / "extras/reporting_manifest.json")
    for entry in ("spatial_overview_figure", "gene_selection", "gt_overlay", "training_figure"):
        assert report["reports"][entry]["status"] == "available", entry
    for name in (
        "figures/slide_overview.png",
        "figures/gene_selection.png",
        "figures/gt_overlay.png",
        "figures/training.png",
    ):
        path = run_dir / name
        assert path.is_file() and path.stat().st_size > 100, f"Missing/empty: {path}"
    assert (run_dir / "extras/spatial_clean_diagnostics.json").is_file()
