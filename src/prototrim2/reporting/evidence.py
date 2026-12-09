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

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from ..records import RoleRecord, RunRecords, collapse_arc_truth

SCHEMA_VERSION = "prototrim2.reporting.evidence.v1"
SPATIAL_DATASET = "spatial_niche_v4_clean"


def has_edge_truth(bundle: Any) -> bool:
    return bool(getattr(bundle, "truth", None))


def _generic_auroc(role: RoleRecord, truth: dict[str, Any] | None) -> float | None:
    if truth is None or "edge_truth" not in truth or role.arc_uid is None:
        return None
    labels = collapse_arc_truth(
        np.asarray(truth["edge_truth"], dtype=bool),
        np.asarray(role.arc_uid, dtype=np.int64),
        role.num_edges,
    )
    if labels.size == 0 or not labels.any() or labels.all():
        return None
    return float(roc_auc_score(labels, np.asarray(role.edge_probabilities, dtype=np.float64)))


def role_evidence(records: RunRecords, bundle: Any, role: str) -> dict[str, dict[str, Any]]:
    """Per-unit evidence keyed by graph id (examples) or parent id (prototypes)."""
    dataset = str(getattr(bundle, "name", ""))
    witness_units: dict[str, dict[str, Any]] = {}
    if dataset == SPATIAL_DATASET:
        from ..diagnostics.spatial_v4_clean_witness import _role_units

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
