"""Deterministic reporting example and prototype selection."""

from __future__ import annotations

import json
from pathlib import Path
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
