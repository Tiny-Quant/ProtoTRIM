"""Prediction headline metrics (Phase 2).

    Accuracy = (1/N) sum_i 1(yhat_i == y_i)
    BAcc     = (1/|C_present|) sum_{c in C_present} TP_c / (TP_c + FN_c)

Pure functions over canonical records: no model, no dataset, no torch.
"""

from __future__ import annotations

import numpy as np

from .base import MetricValue, not_applicable


def accuracy(records) -> MetricValue:
    """``(1/N) sum_i 1(yhat_i == y_i)``."""
    if not records.examples:
        return not_applicable("no evaluated examples")
    labels = records.labels
    predictions = records.predictions
    hits = int((labels == predictions).sum())
    total = int(labels.shape[0])
    return MetricValue(
        value=hits / total, n=total, n_defined=total, n_undefined=0,
        detail={"correct": hits},
    )


def balanced_accuracy(records, num_classes: int | None = None) -> MetricValue:
    """Mean per-class recall over classes **present in the true labels**.

    A class with no evaluated examples has undefined recall and is excluded
    from the average, not counted as ``0``.  A class that is present but never
    predicted contributes recall ``0`` and **is** included: that is a genuine
    failure, not an undefined observation.

    ``n_classes_present`` and ``n_classes_total`` are always recorded so a run
    where they differ is auditable.
    """
    if not records.examples:
        return not_applicable("no evaluated examples")
    labels = records.labels
    predictions = records.predictions
    total_classes = int(num_classes if num_classes is not None else records.num_classes)

    recalls: list[float] = []
    per_class: dict[str, float | None] = {}
    for class_index in range(total_classes):
        mask = labels == class_index
        support = int(mask.sum())
        if support == 0:
            per_class[f"class_{class_index}"] = None
            continue
        recall = float((predictions[mask] == class_index).sum()) / support
        per_class[f"class_{class_index}"] = recall
        recalls.append(recall)

    if not recalls:
        return not_applicable(
            "no class present in the evaluated partition",
            n_classes_total=total_classes,
        )
    return MetricValue(
        value=float(np.mean(recalls)),
        n=int(labels.shape[0]), n_defined=len(recalls),
        n_undefined=total_classes - len(recalls),
        detail={
            "n_classes_present": len(recalls),
            "n_classes_total": total_classes,
            "per_class_recall": per_class,
        },
    )
