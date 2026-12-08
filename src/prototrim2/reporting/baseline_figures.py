"""Standard training, stage-panel and prototype figures (artifact-only consumers).

Every renderer here reads finalized run artifacts (``training_history.json``,
``stage_panels.json``, ``final_panel.json``, ``extras/diagnostics.json``) or the
canonical test ``RunRecords``. None calls the model, draws random numbers, or
touches parameters, BatchNorm buffers, optimizer state, or checkpoint selection.
Each figure either exists or has an explicit ``reason`` in the reporting manifest.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from ..metrics.macro_f1 import macro_f1_block
from .manifest import build_reporting_manifest, write_reporting_manifest

TRAINING_FIGURE = "figures/training.png"
STAGE_PANEL_FIGURE = "figures/stage_panel.png"
PROTOTYPE_GALLERY_FIGURE = "figures/prototypes/gallery.png"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _value(row: dict[str, Any], key: str) -> float:
    raw = row.get(key)
    if raw is None:
        return math.nan
    try:
        return float(raw)
    except (TypeError, ValueError):
        return math.nan


def _unavailable(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "reason": reason, "path": None}


def render_training_figure(run_dir: Path, out_root: Path | None = None) -> dict[str, Any]:
    """Validation trajectory with stage boundaries, FF reference and selected checkpoints."""
    history_path = run_dir / "training_history.json"
    panels_path = run_dir / "stage_panels.json"
    if not history_path.is_file() or not panels_path.is_file():
        return _unavailable("training_history.json or stage_panels.json missing")
    history = _load(history_path)
    panels = _load(panels_path)
    if not history:
        return _unavailable("training_history.json is empty")

    x = np.arange(len(history), dtype=float)
    bacc = np.array([_value(r, "validation_balanced_accuracy") for r in history])
    ce = np.array([_value(r, "validation_ce") for r in history])
    inst = np.array([_value(r, "validation_instance_rho_p") for r in history])
    proto = np.array([_value(r, "validation_prototype_rho_p") for r in history])
    ff_bacc = np.array([_value(r, "ff_balanced_accuracy") for r in history])
    has_ff = bool(np.isfinite(ff_bacc).any())

    stages = []
    for stage in panels:
        rows = [i for i, r in enumerate(history) if r.get("stage") == stage]
        if not rows:
            continue
        stages.append((stage, rows[0], rows[-1], panels[stage].get("best_epoch")))
    figure = Figure(figsize=(11, 8))
    axes = figure.subplots(2, 2)
    panels_data = [
        (axes[0, 0], bacc, "validation balanced accuracy (active state)"),
        (axes[0, 1], ce, "validation CE (active state)"),
        (axes[1, 0], inst, "instance expected retention rho_p"),
        (axes[1, 1], proto, "prototype expected retention rho_p"),
    ]
    for axis, series, title in panels_data:
        axis.plot(x, series, color="#1f4e79", label="active state")
        if axis is axes[0, 0] and has_ff:
            axis.plot(
                x, ff_bacc, color="#c0504d", linestyle="--", label="FF reference (same checkpoint)"
            )
            axis.legend(fontsize=8)
        if axis is axes[0, 0] and not has_ff:
            axis.text(
                0.02,
                0.02,
                "FF per-epoch reference unavailable",
                transform=axis.transAxes,
                fontsize=8,
            )
        for stage, first, _last, best in stages:
            axis.axvline(first, color="grey", linewidth=0.8)
            axis.text(
                first,
                axis.get_ylim()[1] if np.isfinite(series).any() else 0.0,
                f" {stage}",
                fontsize=7,
                va="top",
            )
            if best is not None:
                index = first + int(best) - 1
                if 0 <= index < len(history):
                    axis.plot([index], [series[index]], marker="*", color="#d4a017", markersize=12)
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("global epoch")
    axes[1, 1].text(
        0.02, 0.9, "stars: selected stage checkpoint", transform=axes[1, 1].transAxes, fontsize=7
    )
    figure.suptitle("Training trajectory (validation partition; stage boundaries shown)")
    figure.tight_layout()
    root = out_root or run_dir
    target = root / TRAINING_FIGURE
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=120)
    return {
        "status": "available",
        "path": TRAINING_FIGURE,
        "reason": None
        if has_ff
        else "FF per-epoch reference unavailable; FF shown only in stage panels",
        "ff_per_epoch": has_ff,
        "stages": [s[0] for s in stages],
    }


def render_stage_panel_figure(run_dir: Path, out_root: Path | None = None) -> dict[str, Any]:
    """FF/MF/FM/MM bars from the final development panel (validation partition)."""
    path = run_dir / "final_panel.json"
    if not path.is_file():
        return _unavailable("final_panel.json missing")
    panel = _load(path)
    states = [s for s in ("FF", "MF", "FM", "MM") if s in panel]
    if not states:
        return _unavailable("final_panel.json has no FF/MF/FM/MM entries")
    acc = [_value(panel[s], "accuracy") for s in states]
    bacc = [_value(panel[s], "balanced_accuracy") for s in states]
    inst = [_value(panel[s], "instance_rho_p") for s in states]
    proto = [_value(panel[s], "prototype_rho_p") for s in states]
    figure = Figure(figsize=(9, 5))
    axis = figure.subplots(1, 1)
    xs = np.arange(len(states))
    width = 0.35
    axis.bar(xs - width / 2, acc, width, label="accuracy", color="#1f4e79")
    axis.bar(xs + width / 2, bacc, width, label="balanced accuracy", color="#7fa7d0")
    for i, _s in enumerate(states):
        note = (
            f"inst rho_p={inst[i]:.2f}\nproto rho_p={proto[i]:.2f}"
            if np.isfinite(inst[i]) or np.isfinite(proto[i])
            else "full graph"
        )
        axis.text(i, 0.02, note, ha="center", fontsize=7, color="white")
    axis.set_xticks(xs, states)
    axis.set_ylim(0, 1.05)
    axis.legend(fontsize=8)
    axis.set_title("Four-state panel, validation partition (final_panel.json)", fontsize=10)
    target = (out_root or run_dir) / STAGE_PANEL_FIGURE
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=120)
    return {"status": "available", "path": STAGE_PANEL_FIGURE, "reason": None}


def render_prototype_gallery(run_dir: Path, out_root: Path | None = None) -> dict[str, Any]:
    """Per-slot usage fraction with real parent identity (from canonical diagnostics)."""
    path = run_dir / "extras" / "diagnostics.json"
    if not path.is_file():
        return _unavailable("extras/diagnostics.json missing")
    prototypes = _load(path).get("prototypes", {})
    if prototypes.get("status") != "available":
        return _unavailable(f"prototype diagnostics status: {prototypes.get('status')}")
    slots = prototypes.get("slots", [])
    if not slots:
        return _unavailable("no prototype slots in diagnostics")
    labels = [f"{s['slot_id']} (parent {s['parent_graph_id']})" for s in slots]
    usage = [float(s.get("usage_fraction") or 0.0) for s in slots]
    figure = Figure(figsize=(9, 0.5 + 0.35 * len(slots))) # NOTE: Depends on slots not fixed # of prototypes. 
    axis = figure.subplots(1, 1)
    axis.barh(range(len(slots)), usage, color="#1f4e79")
    axis.set_yticks(range(len(slots)), labels, fontsize=7)
    axis.invert_yaxis()
    axis.set_xlabel("usage fraction (test assignments)")
    axis.set_title("Prototype slots: parent identity and usage", fontsize=10)
    target = (out_root or run_dir) / PROTOTYPE_GALLERY_FIGURE
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(target, dpi=120)
    return {"status": "available", "path": PROTOTYPE_GALLERY_FIGURE, "reason": None}


def render_run_figures(run_dir: Path, out_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Render the three standard figures; ``out_root`` redirects output (sidecar use)."""
    return {
        "training_figure": render_training_figure(run_dir, out_root),
        "stage_panel_figure": render_stage_panel_figure(run_dir, out_root),
        "prototype_gallery": render_prototype_gallery(run_dir, out_root),
    }


def merge_run_figures(run_dir: Path, reporting_manifest: dict[str, Any]) -> dict[str, Any]:
    """Add the standard figure entries to the reporting manifest and rewrite it."""
    reports = dict(reporting_manifest["reports"])
    reports.update(render_run_figures(run_dir))
    manifest = build_reporting_manifest(reporting_manifest["run_id"], reports)
    write_reporting_manifest(
        run_dir / "extras" / "reporting_manifest.json", manifest, root=run_dir
    )
    return manifest


def structural_macro_f1_audit(records: Any) -> dict[str, Any]:
    """Pooled per-class edge F1 for instance and prototype rationales (canonical test records).

    Classes are true labels for instances and class indices for prototypes. Support
    is the number of examples in the class. Counts are pooled over unique edges.
    """
    result: dict[str, Any] = {}
    for role in ("instance", "prototype"):
        counts: dict[str, dict[str, float]] = {}
        if role == "instance":
            pairs = [(str(int(e.true_label)), e.instance) for e in records.examples]
        else:
            pairs = [(str(int(p.class_index)), p.rationale) for p in records.prototypes]
        if not pairs or all(r.edge_truth is None for _, r in pairs):
            result[role] = {
                "status": "unavailable",
                "reason": "dataset supplies no structural edge truth",
            }
            continue
        for name, role_record in pairs:
            entry = counts.setdefault(
                f"class_{name}", {"tp": 0.0, "fp": 0.0, "fn": 0.0, "support": 0.0}
            )
            entry["support"] += 1.0
            if role_record.edge_truth is None:
                continue
            truth = np.asarray(role_record.edge_truth, dtype=bool)
            hard = np.asarray(role_record.edge_hard, dtype=bool)
            entry["tp"] += float(np.logical_and(truth, hard).sum())
            entry["fp"] += float(np.logical_and(~truth, hard).sum())
            entry["fn"] += float(np.logical_and(truth, ~hard).sum())
        result[role] = {"status": "available", **macro_f1_block(counts)}
    return result
