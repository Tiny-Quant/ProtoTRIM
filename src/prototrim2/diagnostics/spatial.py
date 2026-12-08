"""Spatial-simulation diagnostics (Phase 2).

Two required dataset-specific diagnostics, neither of which is a headline
metric and neither of which asserts that the desired behaviour occurs.

**Semantic specialization.** Do prototypes align with the simulator's known
latent subtypes (interior / island / interface / mixed)?  Prototype labels are
arbitrary, so the primary scalar must be permutation-invariant: normalized
mutual information between the dominant-prototype assignment and the known
subtype.  Purity is a secondary diagnostic.

**Noise-feature rejection.** Does the feature masker preferentially discard the
genes the simulator deliberately generated as nuisance?  This is *not* exact
marker-gene recovery and *not* a complete feature ground truth: it only asks
about channels the simulator already labelled as noise.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..metrics.base import macro_mean

# ---------------------------------------------------------------------------
# Semantic specialization
# ---------------------------------------------------------------------------


def _entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    probabilities = counts[counts > 0].astype(np.float64) / total
    return -float((probabilities * np.log(probabilities)).sum())


def normalized_mutual_information(table: np.ndarray) -> float | None:
    """Symmetric-normalized MI of a contingency table.

        NMI = I(X;Y) / sqrt(H(X) H(Y))

    Permutation-invariant in both axes by construction: the table's rows and
    columns may be relabelled without changing I, H(X) or H(Y).  Returns
    ``None`` when either margin is degenerate (a single occupied row or
    column), where NMI is undefined rather than 0.
    """
    total = float(table.sum())
    if total <= 0:
        return None
    row_counts = table.sum(axis=1).astype(np.float64)
    col_counts = table.sum(axis=0).astype(np.float64)
    if int((row_counts > 0).sum()) < 2 or int((col_counts > 0).sum()) < 2:
        return None

    joint = table.astype(np.float64) / total
    row = row_counts / total
    col = col_counts / total
    mutual = 0.0
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            if joint[i, j] > 0.0:
                mutual += joint[i, j] * math.log(joint[i, j] / (row[i] * col[j]))
    h_row = _entropy(row_counts)
    h_col = _entropy(col_counts)
    if h_row <= 0.0 or h_col <= 0.0:
        return None
    return float(mutual / math.sqrt(h_row * h_col))


def purity(table: np.ndarray) -> float | None:
    """Fraction of examples in each prototype's majority subtype.

    Secondary diagnostic: unlike NMI it is not penalised when many prototypes
    share one subtype, so it must not be read as specialization on its own.
    """
    total = float(table.sum())
    if total <= 0:
        return None
    return float(table.max(axis=1).sum() / total)


def semantic_specialization(
    records: Any, subtype_labels: dict[str, str] | None
) -> dict[str, Any]:
    """Prototype x simulator-subtype contingency, NMI and purity, per class.

    Assignment is the dominant true-class prototype ``k*_i`` already stored on
    each record.  Tables are **class-specific** because interior/island
    behaviour may differ by domain; a run-level macro NMI over defined classes
    is also reported, but it never replaces the per-class values.

    Returns an explicit non-applicable payload when the dataset supplies no
    subtype metadata -- never a fabricated value.
    """
    if not subtype_labels:
        return {
            "status": "not_applicable",
            "reason": "dataset supplies no simulator subtype metadata",
        }
    if not records.examples:
        return {"status": "not_applicable", "reason": "no evaluated examples"}

    k = int(records.k_per_class)
    subtypes = sorted({
        subtype_labels[e.graph_id]
        for e in records.examples
        if e.graph_id in subtype_labels
    })
    if not subtypes:
        return {
            "status": "not_applicable",
            "reason": "no evaluated example carries a subtype label",
        }
    subtype_index = {name: position for position, name in enumerate(subtypes)}

    per_class: dict[str, Any] = {}
    nmi_values: list[float | None] = []
    covered = 0
    for example in records.examples:
        if example.graph_id in subtype_labels:
            covered += 1

    by_class: dict[int, np.ndarray] = {}
    for example in records.examples:
        label = subtype_labels.get(example.graph_id)
        if label is None:
            continue
        class_index = int(example.true_label)
        table = by_class.setdefault(class_index, np.zeros((k, len(subtypes)), dtype=np.int64))
        table[int(example.assigned_slot), subtype_index[label]] += 1

    for class_index, table in sorted(by_class.items()):
        total = int(table.sum())
        nmi = normalized_mutual_information(table)
        nmi_values.append(nmi)
        per_class[f"class_{class_index}"] = {
            "contingency": table.tolist(),
            "normalized_contingency": (
                (table.astype(np.float64) / total).tolist() if total else None
            ),
            "nmi": nmi,
            "purity": purity(table),
            "n": total,
            "prototype_slots": list(range(k)),
            "subtypes": subtypes,
        }

    macro = macro_mean(nmi_values, detail={"n_classes": len(by_class)})
    return {
        "status": "available",
        "subtypes": subtypes,
        "assignment": "argmax_k attribution[i, y_i, k]",
        "primary_scalar": "nmi",
        "macro_nmi": macro.to_payload(),
        "per_class": per_class,
        "n_examples_with_subtype": covered,
        "n_examples_total": len(records.examples),
    }


# ---------------------------------------------------------------------------
# Noise-feature rejection
# ---------------------------------------------------------------------------


def _role_records(records: Any, role: str) -> list:
    if role == "instance":
        return [example.instance for example in records.examples]
    if role == "prototype":
        return [prototype.rationale for prototype in records.prototypes]
    raise ValueError(f"unknown role {role!r}")


def noise_feature_rejection(
    records: Any, noise_indices: tuple[int, ...] | None, role: str
) -> dict[str, Any]:
    """Hard-mask retention and rejection of known nuisance channels.

        R_noise = (1/|N|) sum_{f in N} b_f
        Q_noise = 1 - R_noise

    Answers only: does the feature masker preferentially discard genes the
    simulator already labelled as noise?  It is **not** exact marker-gene
    recovery and **not** a complete feature-rationale ground truth.

    Selections outside ``N`` never change the denominator, which is ``|N|``.
    """
    if noise_indices is None:
        return {
            "status": "not_applicable",
            "reason": "dataset declares no noise feature indices",
            "role": role,
        }
    role_records = _role_records(records, role)
    active = [r for r in role_records if r.feature_active]
    if not active:
        return {
            "status": "not_applicable",
            "reason": "feature mask inactive for this role",
            "role": role,
            "feature_state": role_records[0].feature_state if role_records else None,
        }
    indices = np.asarray(sorted(set(int(i) for i in noise_indices)), dtype=np.int64)
    if indices.size == 0:
        return {
            "status": "not_applicable",
            "reason": "empty noise feature index set",
            "role": role,
        }

    retentions: list[float | None] = []
    retained_counts: list[int] = []
    for record in role_records:
        if not record.feature_active:
            retentions.append(None)
            continue
        hard = np.asarray(record.feature_hard, dtype=bool)
        valid = indices[indices < hard.shape[0]]
        if valid.size == 0:
            retentions.append(None)
            continue
        retained = int(hard[valid].sum())
        retained_counts.append(retained)
        retentions.append(float(retained) / float(valid.size))

    retention = macro_mean(retentions, detail={"role": role})
    rejection = (
        None if retention.value is None else float(1.0 - retention.value)
    )
    mean_retained = float(np.mean(retained_counts)) if retained_counts else None
    return {
        "status": "available",
        "role": role,
        "num_noise_features": int(indices.size),
        "noise_retention": retention.to_payload(),
        "noise_rejection": rejection,
        "mean_noise_features_retained": mean_retained,
        "mean_noise_features_rejected": (
            None if mean_retained is None else float(indices.size) - mean_retained
        ),
        "interpretation": (
            "fraction of KNOWN nuisance channels kept by the hard feature "
            "mask; not marker-gene recovery"
        ),
    }


def spatial_diagnostics(
    records: Any,
    *,
    subtype_labels: dict[str, str] | None,
    noise_indices: tuple[int, ...] | None,
) -> dict[str, Any]:
    """All spatial-simulation diagnostics for one atomic run."""
    return {
        "semantic_specialization": semantic_specialization(records, subtype_labels),
        "noise_feature_rejection": {
            role: noise_feature_rejection(records, noise_indices, role)
            for role in ("instance", "prototype")
        },
    }
