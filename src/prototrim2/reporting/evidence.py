"""Ground-truth-aware per-unit evidence and example selection (reporting only).

For every canonical test record this module derives, for the instance and the
prototype role separately:

* ``edge_auroc``: per-unit AUROC of the soft edge probabilities against the
  dataset's edge ground truth (unique undirected edges);
* ``complete_witness``: Clean Spatial v4 only; any-valid complete-witness
  recovery from the ported witness diagnostic (same definition);
* ``hard_retention``: fraction of unique edges kept by the deterministic mask.

Selection is deterministic and fixed before inspecting outputs. Within each
class (and, for Clean Spatial v4, each archetype) the module selects

* ``best``: the unit with the highest witness recovery, then highest AUROC;
* ``worst``: the unit with the lowest witness recovery, then lowest AUROC,
  drawn from all units including correctly predicted ones.

The labels ``best``/``worst`` are used deliberately: a class with no witness
recovery still yields a ``best`` example, and that example is reported with its
``complete_witness`` flag as false. Undefined AUROC sorts last for ``best`` and
first for ``worst`` and is recorded as ``null``.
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

from ..metrics.base import binary_auroc  # noqa: E402
from ..records import RoleRecord, RunRecords, collapse_arc_truth  # noqa: E402
from .export import _safe_id  # noqa: E402

SCHEMA_VERSION = "prototrim2.reporting.evidence.v1"
SPATIAL_DATASET = "spatial_niche_v4_clean"


def has_edge_truth(bundle: Any) -> bool:
    return bool(getattr(bundle, "truth", None))


def _generic_auroc(role: RoleRecord, truth: dict[str, Any] | None) -> float | None:
    if truth is None or truth.get("edge_truth") is None or role.arc_uid is None:
        return None
    labels = collapse_arc_truth(
        np.asarray(truth["edge_truth"], dtype=bool),
        np.asarray(role.arc_uid, dtype=np.int64),
        role.num_edges,
    )
    return binary_auroc(labels, role.edge_probabilities)


def role_evidence(records: RunRecords, bundle: Any, role: str) -> dict[str, dict[str, Any]]:
    """Per-unit evidence keyed by graph id (examples) or parent id (prototypes)."""
    dataset = str(getattr(bundle, "name", ""))
    witness_units: dict[str, dict[str, Any]] = {}
    if dataset == SPATIAL_DATASET:
        from ..diagnostics.spatial_witness import _role_units

        for unit in _role_units(records, bundle, role, random_repeats=0):
            witness_units[str(unit["graph_id"])] = unit

    if role == "instance":
        pairs = [(item.graph_id, item.instance) for item in records.examples]
    elif role == "prototype":
        pairs = [(item.parent_graph_id, item.rationale) for item in records.prototypes]
    else:
        raise ValueError(f"unknown role: {role}")

    result: dict[str, dict[str, Any]] = {}
    for graph_id, rationale in pairs:
        if rationale.edge_hard is None or rationale.edge_probabilities is None:
            continue
        hard = np.asarray(rationale.edge_hard, dtype=bool)
        row: dict[str, Any] = {
            "hard_retention": float(hard.mean()) if hard.size else None,
            "archetype": str(
                bundle.example_metadata.get(graph_id, {}).get("archetype", "unknown")
            ),
        }
        if dataset == SPATIAL_DATASET:
            unit = witness_units.get(str(graph_id))
            if unit is None:
                row.update({"complete_witness": None, "edge_auroc": None,
                            "designated_witness": None})
            else:
                potential = unit["potential_rationale"]
                row.update({
                    "complete_witness": bool(potential["complete_witness_preserved"]),
                    "designated_witness": potential["designated_witness_preserved"],
                    "edge_auroc": potential["auroc"],
                })
        else:
            row.update({
                "complete_witness": None,
                "designated_witness": None,
                "edge_auroc": _generic_auroc(rationale, bundle.truth.get(graph_id)),
            })
        result[str(graph_id)] = row
    return result


def instance_rows(records: RunRecords, bundle: Any) -> list[dict[str, Any]]:
    evidence = role_evidence(records, bundle, "instance")
    rows = []
    for example in records.examples:
        base = evidence.get(str(example.graph_id))
        if base is None:
            continue
        rows.append({
            "graph_id": str(example.graph_id),
            "class": int(example.true_label),
            "predicted": int(example.predicted_label),
            "correct": bool(example.predicted_label == example.true_label),
            "assigned_slot": int(example.assigned_slot),
            **base,
        })
    return rows


def _key(row: dict[str, Any], outcome: str) -> tuple[Any, ...]:
    witness = -1 if row["complete_witness"] is None else int(row["complete_witness"])
    auroc = row["edge_auroc"]
    if outcome == "best":
        value = -np.inf if auroc is None else float(auroc)
        return (witness, value, row["graph_id"])
    value = np.inf if auroc is None else float(auroc)
    return (witness, value, row["graph_id"])


def best_worst_plan(
    rows: list[dict[str, Any]], *, group_by_archetype: bool
) -> dict[str, Any]:
    """Deterministic best/worst selection per class (and archetype)."""
    entries: list[dict[str, Any]] = []
    for class_index in sorted({row["class"] for row in rows}):
        class_rows = [row for row in rows if row["class"] == class_index]
        # Archetypes are enumerated over all units, so a cell absent for this
        # class is reported explicitly as missing rather than silently dropped.
        archetypes = (
            sorted({row["archetype"] for row in rows}) if group_by_archetype else [None]
        )
        for archetype in archetypes:
            members = [
                row for row in class_rows
                if archetype is None or row["archetype"] == archetype
            ]
            for outcome in ("best", "worst"):
                label = f"class{class_index}" + (f"/{archetype}" if archetype else "")
                label += f"/{outcome}"
                if not members:
                    entries.append({"label": label, "class": class_index, "archetype": archetype,
                                    "outcome": outcome, "status": "missing", "graph_id": None,
                                    "reason": "no units in this cell"})
                    continue
                if outcome == "best":
                    chosen = max(members, key=lambda r: _key(r, "best"))
                else:
                    chosen = min(members, key=lambda r: _key(r, "worst"))
                entries.append({
                    "label": label,
                    "class": class_index,
                    "archetype": archetype,
                    "outcome": outcome,
                    "status": "available",
                    "graph_id": chosen["graph_id"],
                    "complete_witness": chosen["complete_witness"],
                    "edge_auroc": chosen["edge_auroc"],
                    "hard_retention": chosen["hard_retention"],
                    "correct": chosen["correct"],
                    "reason": None,
                    "candidates": len(members),
                })
    return {
        "schema_version": SCHEMA_VERSION,
        "rule": (
            "best: max (complete_witness, edge_auroc); "
            "worst: min (complete_witness, edge_auroc); ties by graph_id"
        ),
        "grouping": "class/archetype" if group_by_archetype else "class",
        "entries": entries,
    }


def summarize_cells(rows: list[dict[str, Any]], *, group_by_archetype: bool) -> dict[str, Any]:
    """Per-class (and per-archetype) witness and AUROC with explicit denominators."""
    out: dict[str, Any] = {}
    classes = sorted({row["class"] for row in rows})
    for class_index in classes:
        members = [row for row in rows if row["class"] == class_index]
        cell = _cell(members)
        if group_by_archetype:
            cell["by_archetype"] = {
                archetype: _cell([m for m in members if m["archetype"] == archetype])
                for archetype in sorted({m["archetype"] for m in members})
            }
        out[str(class_index)] = cell
    return out


def _cell(members: list[dict[str, Any]]) -> dict[str, Any]:
    witnesses = [m["complete_witness"] for m in members if m["complete_witness"] is not None]
    aurocs = [m["edge_auroc"] for m in members if m["edge_auroc"] is not None]
    retention = [m["hard_retention"] for m in members if m["hard_retention"] is not None]
    return {
        "n_total": len(members),
        "complete_witness_n_defined": len(witnesses),
        "complete_witness_rate": (
            float(np.mean(witnesses)) if witnesses else None
        ),
        "edge_auroc_n_defined": len(aurocs),
        "edge_auroc_mean": float(np.mean(aurocs)) if aurocs else None,
        "hard_retention_mean": float(np.mean(retention)) if retention else None,
        "accuracy": float(np.mean([m["correct"] for m in members])) if members else None,
    }

# ---------------------------------------------------------------------------
# Evidence figures: ground-truth overlay grid, gene selection, instance-parent
# comparison. All read canonical artifacts or records; none runs the model.
# ---------------------------------------------------------------------------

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
