"""Deterministic reporting example and prototype selection.

Two complementary strategies choose what a run's report contains:

* **coverage**: one canonical example per populated
  class x niche x correctness cell, so the gallery shows typical behaviour
  rather than only the model's best and worst moments;
* **best/worst**: per-class best-correct and worst-margin examples, plus the
  winning/counter-class prototype panels.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any


def select_prototype_panels(
    class_scores: list[float],
    contributions: list[list[float]],
    similarities: list[list[float]],
    weights: list[list[float]],
    slots: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    predicted = max(range(len(class_scores)), key=lambda index: (class_scores[index], -index))
    winning_class = predicted
    alternative = [index for index in range(len(class_scores)) if index != predicted]
    counter_class = (
        max(alternative, key=lambda index: (class_scores[index], -index))
        if alternative else None
    )

    def panel(class_index: int | None) -> dict[str, Any]:
        if class_index is None:
            return {"status": "unavailable", "reason": "fewer than two classes"}
        row = contributions[class_index]
        slot_index = max(range(len(row)), key=lambda index: (row[index], -index))
        slot = slots[class_index * len(row) + slot_index]
        return {
            "status": "available",
            "class_index": class_index,
            "slot_id": slot["slot_id"],
            "slot_index": slot_index,
            "parent_graph_id": slot["parent_graph_id"],
            "similarity": float(similarities[class_index][slot_index]),
            "weight": float(weights[class_index][slot_index]),
            "contribution": float(row[slot_index]),
        }

    return panel(winning_class), panel(counter_class)


def select_report_examples(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selections: list[dict[str, Any]] = []
    classes = sorted({int(record["true_label"]) for record in records})
    for class_index in classes:
        members = [record for record in records if int(record["true_label"]) == class_index]
        correct = [record for record in members if record["correct"]]
        if correct:
            best = min(
                correct,
                key=lambda record: (
                    -float(record["confidence"]), str(record["graph_id"])
                ),
            )
            selections.append({
                **best, "role": "best_correct", "status": "available", "reason": None,
            })
        else:
            selections.append({
                "role": "best_correct", "true_class": class_index,
                "status": "unavailable", "graph_id": None,
                "correct": None, "confidence": None, "true_class_margin": None,
                "reason": f"no correctly classified examples with true class {class_index}",
            })
        worst = min(
            members,
            key=lambda record: (
                float(record["true_class_margin"]), str(record["graph_id"])
            ),
        )
        selections.append({
            **worst,
            "role": "worst_margin",
            "status": "available",
            "reason": "minimum true-class margin",
        })
    return selections


def write_selection(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(target)


# ---------------------------------------------------------------------------
# Coverage selection
# ---------------------------------------------------------------------------

COVERAGE_SCHEMA_VERSION = "prototrim2.coverage.v1"
REPRESENTATIVE_RULE = "closest_to_median_true_class_margin"


def _cell_reason(class_index: int, niche: str | None, correct: bool) -> str:
    niche_part = f", niche {niche}" if niche is not None else ""
    state = "correct" if correct else "incorrect"
    return (
        f"no example in the evaluated split with true class {class_index}"
        f"{niche_part}, {state}"
    )


def choose_representative(members: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the most typical member of a populated cell.

    The representative is the member whose true-class margin is closest to the
    cell median, with ``graph_id`` breaking ties.  Using the median rather than
    an extreme avoids a gallery made entirely of the model's best and worst
    moments, which is misleading when judging routine behaviour.
    """
    if not members:
        raise ValueError("cannot choose a representative from an empty cell")
    margins = [float(record["true_class_margin"]) for record in members]
    centre = median(margins)
    return min(
        members,
        key=lambda record: (
            abs(float(record["true_class_margin"]) - centre),
            str(record["graph_id"]),
        ),
    )


def coverage_axes(
    records: list[dict[str, Any]], niches: tuple[str, ...] | None
) -> dict[str, list[Any]]:
    """Axes of the requested grid.

    ``niche`` collapses to ``[None]`` for datasets without niche metadata, so
    the grid degenerates to class x correctness and the generic path stays
    valid.
    """
    classes = sorted({int(record["true_label"]) for record in records})
    niche_axis: list[Any] = list(niches) if niches else [None]
    return {"class": classes, "niche": niche_axis, "correct": [True, False]}


def select_coverage_examples(
    records: list[dict[str, Any]],
    *,
    niches: tuple[str, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return ``(cells, coverage)`` over class x niche x correctness.

    ``records`` must provide ``graph_id``, ``true_label``, ``correct``,
    ``true_class_margin`` and, when ``niches`` is given, ``niche``.
    """
    axes = coverage_axes(records, niches)
    cells: list[dict[str, Any]] = []
    populated = 0
    for class_index in axes["class"]:
        for niche in axes["niche"]:
            for correct in axes["correct"]:
                members = [
                    record
                    for record in records
                    if int(record["true_label"]) == class_index
                    and bool(record["correct"]) is correct
                    and (niche is None or record.get("niche") == niche)
                ]
                cell: dict[str, Any] = {
                    "class": class_index,
                    "niche": niche,
                    "correct": correct,
                    "candidates": len(members),
                }
                if not members:
                    # Explicitly missing.  Never substituted from another cell.
                    cell.update({
                        "status": "missing",
                        "graph_id": None,
                        "reason": _cell_reason(class_index, niche, correct),
                    })
                else:
                    chosen = choose_representative(members)
                    populated += 1
                    cell.update({
                        "status": "available",
                        "graph_id": str(chosen["graph_id"]),
                        "true_class_margin": float(chosen["true_class_margin"]),
                        "confidence": float(chosen["confidence"]),
                        "predicted_label": int(chosen["predicted_label"]),
                        "reason": None,
                    })
                cells.append(cell)
    coverage = {
        "schema_version": COVERAGE_SCHEMA_VERSION,
        "kind": "class_niche_correctness",
        "axes": axes,
        "representative_rule": REPRESENTATIVE_RULE,
        "requested_cells": len(cells),
        "populated_cells": populated,
        "missing_cells": len(cells) - populated,
        "cells": cells,
    }
    return cells, coverage
