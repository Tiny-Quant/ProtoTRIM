"""Whole-slide spatial overview reporting.

One three-panel figure plus a machine-readable node table for datasets that
expose real tissue coordinates.

Scope discipline: this module **displays** predictions, it does not define
them.  Predictions arrive already computed by the canonical deterministic
forward over the existing target-example set; no additional tissue node is
given a prediction and no metric is affected.  Train and validation
predictions are shown for context only and are labelled as such.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .palette import (  # noqa: E402
    AMBIGUOUS_COLOR,
    BASE_EDGE,
    CONTEXT_COLOR,
    CORRECT_COLOR,
    INCORRECT_COLOR,
    SPLIT_OUTLINE,
    class_color,
)

SLIDE_SCHEMA_VERSION = "prototrim2.slide.v1"

#: Three distinct node populations.  Conflating the last two would hide the
#: fact that a node was eligible to be a target but was never sampled.
ELIGIBILITY = ("target", "eligible_unsampled", "ambiguous")


def build_slide_table(
    global_nodes: dict[str, np.ndarray],
    *,
    predictions: dict[str, dict[str, Any]],
    splits: dict[str, str],
    dataset: str,
    data_hash: str | None,
) -> dict[str, Any]:
    """Join the whole-section node table with per-target predictions.

    ``predictions`` is keyed by ``graph_id`` and must come from the canonical
    deterministic forward at the final checkpoint.  Nodes without a
    ``graph_id`` keep ``None`` for every prediction field.
    """
    graph_ids = list(global_nodes["graph_id"])
    predicted: list[int | None] = []
    correct: list[bool | None] = []
    split_of: list[str | None] = []
    for graph_id in graph_ids:
        record = predictions.get(graph_id) if graph_id is not None else None
        if record is None:
            predicted.append(None)
            correct.append(None)
            split_of.append(None)
            continue
        predicted.append(int(record["predicted_label"]))
        correct.append(bool(record["correct"]))
        split_of.append(splits.get(str(graph_id)))
    return {
        "schema_version": SLIDE_SCHEMA_VERSION,
        "dataset": dataset,
        "data_hash": data_hash,
        "num_nodes": int(len(graph_ids)),
        "nodes": {
            "global_node_id": [int(value) for value in global_nodes["global_node_id"]],
            "x": [float(value) for value in global_nodes["x"]],
            "y": [float(value) for value in global_nodes["y"]],
            "gt_domain": [int(value) for value in global_nodes["gt_domain"]],
            "niche": [str(value) for value in global_nodes["niche"]],
            "eligibility": [str(value) for value in global_nodes["eligibility"]],
            "graph_id": [None if value is None else str(value) for value in graph_ids],
            "split": split_of,
            "predicted_domain": predicted,
            "correct": correct,
        },
    }


def write_slide_nodes(path: str | Path, table: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(table, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(target)
    return target


def _scatter(axis, xs, ys, colors, *, size, outlines=None, linewidths=None, zorder=2):
    axis.scatter(
        xs, ys, c=colors, s=size, zorder=zorder,
        edgecolors="none" if outlines is None else outlines,
        linewidths=0.0 if linewidths is None else linewidths,
    )


def render_slide_overview(
    table: dict[str, Any],
    out_path: str | Path,
    *,
    num_classes: int,
    edges: np.ndarray | None = None,
    title: str = "",
) -> Path:
    """Three-panel tissue overview: ground truth, prediction, correctness.

    Panel A shows every tissue node.  Panels B and C colour only the evaluated
    target examples; all other tissue is drawn neutrally as spatial context.

    Edges are drawn very faintly in panel A only: at ~6.6 mean degree a full
    mesh over the whole section obscures the domain fill that panel A exists
    to show, and panels B and C would be unreadable.
    """
    nodes = table["nodes"]
    xs = np.asarray(nodes["x"], dtype=float)
    ys = np.asarray(nodes["y"], dtype=float)
    gt = np.asarray(nodes["gt_domain"], dtype=int)
    eligibility = np.asarray(nodes["eligibility"], dtype=object)
    is_target = eligibility == "target"
    is_ambiguous = eligibility == "ambiguous"
    is_unsampled = eligibility == "eligible_unsampled"

    figure, axes = plt.subplots(1, 3, figsize=(16.5, 6.8), constrained_layout=True)

    # ---- Panel A: ground-truth domain over the whole tissue --------------
    axis = axes[0]
    if edges is not None and len(edges):
        segments = np.asarray(edges, dtype=np.int64)
        axis.plot(
            np.stack([xs[segments[:, 0]], xs[segments[:, 1]]]),
            np.stack([ys[segments[:, 0]], ys[segments[:, 1]]]),
            color=BASE_EDGE, linewidth=0.25, alpha=0.06, zorder=1,
        )
    _scatter(axis, xs, ys, [class_color(value) for value in gt], size=14)
    axis.set_title(
        f"A. GROUND-TRUTH DOMAIN\nall {len(xs)} tissue nodes "
        f"({int(is_target.sum())} targets, {int(is_unsampled.sum())} eligible-unsampled, "
        f"{int(is_ambiguous.sum())} ambiguous)", fontsize=9.5
    )

    # ---- Panel B: predicted domain on evaluated targets only -------------
    axis = axes[1]
    _scatter(axis, xs[is_ambiguous], ys[is_ambiguous], AMBIGUOUS_COLOR, size=6)
    _scatter(axis, xs[is_unsampled], ys[is_unsampled], CONTEXT_COLOR, size=6)
    predicted = nodes["predicted_domain"]
    _draw_targets(
        axis, xs, ys, is_target, nodes,
        [class_color(int(predicted[i])) for i in np.flatnonzero(is_target)],
    )
    axis.set_title(
        f"B. PREDICTED DOMAIN\n{int(is_target.sum())} evaluated targets; "
        "other tissue is context", fontsize=10
    )

    # ---- Panel C: correctness on evaluated targets only ------------------
    axis = axes[2]
    _scatter(axis, xs[is_ambiguous], ys[is_ambiguous], AMBIGUOUS_COLOR, size=6)
    _scatter(axis, xs[is_unsampled], ys[is_unsampled], CONTEXT_COLOR, size=6)
    correct = nodes["correct"]
    _draw_targets(
        axis, xs, ys, is_target, nodes,
        [
            CORRECT_COLOR if correct[i] else INCORRECT_COLOR
            for i in np.flatnonzero(is_target)
        ],
    )
    hits = sum(1 for i in np.flatnonzero(is_target) if correct[i])
    axis.set_title(
        f"C. CORRECTNESS\n{hits}/{int(is_target.sum())} correct over all splits "
        "(test metrics remain test-only)", fontsize=10
    )

    for axis in axes:
        axis.set_aspect("equal")
        axis.axis("off")

    handles = [
        Patch(facecolor=class_color(index), edgecolor="none", label=f"domain {index}")
        for index in range(int(num_classes))
    ]
    handles += [
        Patch(facecolor=CONTEXT_COLOR, edgecolor="none", label="eligible, not sampled"),
        Patch(facecolor=AMBIGUOUS_COLOR, edgecolor="#bbbbbb", label="ambiguous (never a target)"),
        Patch(facecolor=CORRECT_COLOR, edgecolor="none", label="correct"),
        Patch(facecolor=INCORRECT_COLOR, edgecolor="none", label="incorrect"),
    ]
    handles += [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
               markeredgecolor=colour, markeredgewidth=max(width, 0.8),
               linestyle=style, markersize=9, label=f"{name} split")
        for name, (colour, style, width) in SPLIT_OUTLINE.items()
    ]
    figure.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6),
                  frameon=False, fontsize=8)
    if title:
        figure.suptitle(title, fontsize=12)

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return target


def _draw_targets(axis, xs, ys, is_target, nodes, colors) -> None:
    """Target nodes: fill = value being shown, outline = split membership."""
    indices = np.flatnonzero(is_target)
    splits = nodes["split"]
    for name, (colour, style, width) in SPLIT_OUTLINE.items():
        selected = [i for i in indices if splits[i] == name]
        if not selected:
            continue
        position = {value: offset for offset, value in enumerate(indices)}
        axis.scatter(
            xs[selected], ys[selected],
            c=[colors[position[i]] for i in selected],
            s=26, zorder=3, edgecolors=colour, linewidths=width,
            linestyle=style,
        )
