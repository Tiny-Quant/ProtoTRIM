"""Instance-conditioned sparse feature-selection metrics for spatial tasks."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _mean_defined(values: list[float | None]) -> dict[str, Any]:
    defined = [float(value) for value in values if value is not None and np.isfinite(value)]
    return {
        "value": float(np.mean(defined)) if defined else None,
        "defined": len(defined),
        "total": len(values),
    }


def _role_rows(records: Any, role: str) -> list[tuple[Any, str | None]]:
    if role == "instance":
        return [(example.instance, example.stratum) for example in records.examples]
    if role == "prototype":
        return [
            (prototype.rationale, prototype.specialization_label)
            for prototype in records.prototypes
        ]
    raise ValueError(f"unknown feature-selection role {role!r}")


def role_feature_selection(records: Any, role: str) -> dict[str, Any]:
    rows = _role_rows(records, role)
    active = [(record, label) for record, label in rows if record.feature_active]
    if not active:
        return {"status": "not_applicable", "reason": "feature selection inactive", "role": role}

    score_sets: list[float | None] = []
    selected_sets: list[float | None] = []
    noise_rejection: list[float | None] = []
    signal_retention: list[float | None] = []
    auroc_per_example: list[float | None] = []
    auprc_per_example: list[float | None] = []
    for record, _subtype in rows:
        if not record.feature_active:
            score_sets.append(None)
            selected_sets.append(None)
            noise_rejection.append(None)
            signal_retention.append(None)
            continue
        scores = np.asarray(record.feature_probabilities, dtype=np.float64)
        hard = np.asarray(record.feature_hard, dtype=bool)
        names = record.feature_names or tuple(str(index) for index in range(scores.size))
        if len(names) != scores.size:
            raise ValueError("feature names do not align with feature-selection scores")
        signal = np.asarray([name.startswith("marker_") for name in names], dtype=bool)
        noise = np.asarray([name.startswith("nuisance_") for name in names], dtype=bool)
        score_sets.append(float(scores.mean()) if scores.size else None)
        selected_sets.append(float(hard.mean()) if hard.size else None)
        noise_rejection.append(1.0 - float(hard[noise].mean()) if bool(noise.any()) else None)
        signal_retention.append(float(hard[signal].mean()) if bool(signal.any()) else None)
        if signal.any() and noise.any():
            labels = np.concatenate(
                (
                    np.ones(int(signal.sum()), dtype=np.int64),
                    np.zeros(int(noise.sum()), dtype=np.int64),
                )
            )
            values = np.concatenate((scores[signal], scores[noise]))
            auroc_per_example.append(float(roc_auc_score(labels, values)))
            auprc_per_example.append(float(average_precision_score(labels, values)))
        else:
            auroc_per_example.append(None)
            auprc_per_example.append(None)

    specialization: dict[str, Any] = {
        "status": "unavailable",
        "reason": "spatial simulation does not declare subtype-specific marker gene sets",
        "subtype_provenance": "prototype parent niche metadata, independent of feature mask",
    }
    return {
        "status": "available",
        "role": role,
        "active_examples": len(active),
        "mean_continuous_gate": _mean_defined(score_sets),
        "mean_hard_retained_fraction": _mean_defined(selected_sets),
        "noise_gene_rejection": _mean_defined(noise_rejection),
        "signal_gene_retention": _mean_defined(signal_retention),
        "feature_auroc_signal_vs_noise": _mean_defined(auroc_per_example),
        "feature_auprc_signal_vs_noise": _mean_defined(auprc_per_example),
        "prototype_subtype_marker_specialization": specialization,
    }


def feature_selection_diagnostics(records: Any) -> dict[str, Any]:
    """Role-separated continuous/hard feature-selection diagnostics."""
    return {role: role_feature_selection(records, role) for role in ("instance", "prototype")}
