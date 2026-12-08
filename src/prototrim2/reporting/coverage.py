"""Deterministic class x niche x correctness example coverage.

The previous gallery kept two examples per class (best-correct, worst-margin).
That is a cherry-picked extreme view: it cannot show how the model behaves on a
*typical* member of each within-class configuration, and it silently hides
whole categories.

This module enumerates the full requested grid instead, selects at most one
canonical example per populated cell, and records empty cells explicitly.  It
never backfills a missing cell from a neighbouring category.
"""

from __future__ import annotations

from statistics import median
from typing import Any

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
