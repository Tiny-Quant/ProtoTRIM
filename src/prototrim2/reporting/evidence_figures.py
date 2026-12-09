"""Evidence figures: ground-truth overlay grid, gene selection, instance-parent comparison.

All three read canonical artifacts or canonical records only. None runs the
model. Each returns the standard manifest entry (``status``/``path``/``reason``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..records import RunRecords  # noqa: E402
from .evidence import role_evidence  # noqa: E402
from .export import _safe_id  # noqa: E402

GT_OVERLAY = "figures/gt_overlay.png"
GENE_SELECTION = "figures/gene_selection.png"
COMPARISON = "figures/comparison.png"
COMPARISON_DATA = "extras/comparison.json"


def _unavailable(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "path": None, "reason": reason}


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def render_gt_overlay(root: Path, entries: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    """Grid of ground-truth-overlaid example renderings for the selected best/worst units."""
    available = [e for e in entries if e.get("status") == "available"]
    if not available:
        return _unavailable(f"{dataset}: no selected units with ground truth")
    columns = 2
    rows = math.ceil(len(available) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(9 * columns, 5.2 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, entry in zip(axes.ravel(), available, strict=False):
        path = root / "figures" / f"example_{_safe_id(entry['graph_id'])}.png"
        if path.is_file():
            axis.imshow(plt.imread(path))
        witness = entry.get("complete_witness")
        auroc = _finite(entry.get("edge_auroc"))
        caption = (
            f"{entry['label']} | {entry['graph_id']}\n"
            f"complete witness: {'n/a' if witness is None else witness} | "
            f"edge AUROC: {'undefined' if auroc is None else f'{auroc:.3f}'}"
        )
        axis.set_title(caption, fontsize=9)
    figure.suptitle(
        f"{dataset}: ground-truth overlays, best and worst recovery per class", fontsize=12
    )
    target = root / GT_OVERLAY
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(target, dpi=110)
    plt.close(figure)
    return {"status": "available", "path": GT_OVERLAY, "reason": None,
            "units": [e["graph_id"] for e in available]}


def render_gene_selection(root: Path, clean_block: dict[str, Any]) -> dict[str, Any]:
    """Gene retention by group (informative, context, housekeeping, pure background)."""
    panels = []
    for role in ("instance", "prototype"):
        features = clean_block["roles"][role].get("features", {})
        if features.get("status") != "available":
            return _unavailable(f"{role} gene-selection metrics not applicable")
        panels.append((role, features))
    groups = [
        ("informative", "informative_retention"),
        ("context", "context_retention"),
        ("housekeeping", "housekeeping_retention"),
        ("pure background", "pure_background_retention"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), squeeze=False)
    for axis, (role, features) in zip(axes[0], panels, strict=True):
        values = [_finite(features.get(key)) or 0.0 for _, key in groups]
        axis.bar([label for label, _ in groups], values, color="#1f4e79")
        for index, value in enumerate(values):
            axis.text(index, value + 0.01, f"{value:.2f}", ha="center", fontsize=8)
        axis.set_ylim(0, 1.05)
        axis.set_ylabel("mean hard retention")
        auroc = _finite(features.get("informative_auroc"))
        axis.set_title(
            f"{role} (n={features.get('n_units')}); informative AUROC "
            + ("undefined" if auroc is None else f"{auroc:.3f}"),
            fontsize=10,
        )
    target = root / GENE_SELECTION
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(target, dpi=110)
    plt.close(figure)
    return {"status": "available", "path": GENE_SELECTION, "reason": None}


def render_comparison(
    root: Path,
    records: RunRecords,
    bundle: Any,
    selected_graph_ids: list[str],
) -> dict[str, Any]:
    """Instance versus assigned-parent rationale for each selected example.

    Reports edge AUROC when ground truth exists and hard retention always, plus
    the instance-to-parent similarity used by the classifier. Parent rationales
    are the canonical prototype records (training parents), labelled in-sample.
    """
    instance = role_evidence(records, bundle, "instance")
    parent = role_evidence(records, bundle, "prototype")
    examples = {str(item.graph_id): item for item in records.examples}
    slot_by_key = {
        (int(p.class_index), int(p.slot_index)): p for p in records.prototypes
    }
    rows = []
    for graph_id in selected_graph_ids:
        example = examples.get(str(graph_id))
        if example is None:
            continue
        class_index = int(example.true_label)
        prototype = slot_by_key.get((class_index, int(example.assigned_slot)))
        parent_id = None if prototype is None else str(prototype.parent_graph_id)
        parent_row = parent.get(parent_id, {}) if parent_id else {}
        rows.append({
            "graph_id": str(graph_id),
            "class": class_index,
            "correct": bool(example.predicted_label == example.true_label),
            "assigned_slot_id": None if prototype is None else prototype.slot_id,
            "parent_graph_id": parent_id,
            "similarity_to_assigned_parent": float(
                np.asarray(example.similarities, dtype=np.float64)[class_index,
                                                                  int(example.assigned_slot)]
            ),
            "instance_edge_auroc": _finite(instance.get(str(graph_id), {}).get("edge_auroc")),
            "parent_edge_auroc": _finite(parent_row.get("edge_auroc")),
            "instance_hard_retention": instance.get(str(graph_id), {}).get("hard_retention"),
            "parent_hard_retention": parent_row.get("hard_retention"),
            "instance_complete_witness": instance.get(str(graph_id), {}).get("complete_witness"),
            "parent_complete_witness": parent_row.get("complete_witness"),
        })
    data_path = root / COMPARISON_DATA
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(
        json.dumps({"schema_version": "prototrim2.reporting.comparison.v1",
                    "parent_scope": "training parents (in-sample)", "rows": rows},
                   indent=2, default=str),
        encoding="utf-8",
    )
    if not rows:
        return _unavailable("no selected examples to compare")
    has_truth = any(r["instance_edge_auroc"] is not None for r in rows)
    metric = "edge_auroc" if has_truth else "hard_retention"
    left = [r[f"instance_{metric}"] or 0.0 for r in rows]
    right = [r[f"parent_{metric}"] or 0.0 for r in rows]
    figure, axis = plt.subplots(figsize=(max(8, 1.1 * len(rows)), 4.8))
    x = np.arange(len(rows))
    axis.bar(x - 0.2, left, 0.4, label="instance rationale", color="#1f4e79")
    axis.bar(x + 0.2, right, 0.4, label="assigned parent (in-sample)", color="#c0504d")
    for index, row in enumerate(rows):
        axis.text(index, 1.02, f"sim {row['similarity_to_assigned_parent']:.2f}",
                  ha="center", fontsize=7)
    axis.set_xticks(x, [f"c{r['class']}{'' if r['correct'] else ' (wrong)'}" for r in rows],
                    fontsize=8)
    axis.set_ylim(0, 1.12)
    axis.set_ylabel(metric.replace("_", " "))
    axis.set_title("Instance vs assigned prototype parent (similarity above bars)", fontsize=10)
    axis.legend(fontsize=8, loc="lower right")
    target = root / COMPARISON
    figure.tight_layout()
    figure.savefig(target, dpi=110)
    plt.close(figure)
    return {"status": "available", "path": COMPARISON, "reason": None,
            "metric": metric, "rows": len(rows)}
