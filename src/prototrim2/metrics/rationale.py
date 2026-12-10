"""Rationale metrics: motif AUC, retention, mask resolution and feature selection.

Every function consumes canonical ``RunRecords`` role records and returns
either a plain value or a :class:`MetricValue` with definedness bookkeeping.
Undefined observations are excluded and counted, never coerced to zero.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .base import (
    MetricValue,
    binary_auprc,
    binary_auroc,
    macro_mean,
    not_applicable,
    role_units,
)


# ---------------------------------------------------------------------------
# Motif AUC / AUPRC
# ---------------------------------------------------------------------------
# Motif AUC headline metric (Phase 2).
#
# Continuous unique-undirected-edge rationale probabilities scored against the
# dataset's structural edge truth:
#
#     AUC_i^(r) = ROC-AUC( {t_e}_{e in E_i}, {p_e^(r)}_{e in E_i} )
#
# The score is always the **probability** ``p_e``, never the hard mask and never
# a re-thresholded quantity.  Truth is the dataset's arc-level ``edge_truth``
# already collapsed onto unique undirected edges by OR (see
# ``records.collapse_arc_truth``) -- the only correct mapping, since both
# reciprocal PyG arcs share one rationale variable.
#
# Per-example AUC is **undefined** when the truth is single-class (all motif or
# no motif) or the example has no edges.  Run level is the macro mean over
# defined examples: examples differ in edge count, and pooling would weight
# large graphs more heavily.  The pooled value is kept as a labelled diagnostic.
#
# Instance and prototype roles are reported separately and never averaged.

def example_motif_auc(role_record) -> float | None:
    """ROC-AUC for one unit, or ``None`` when undefined."""
    if not role_record.structural_active or not role_record.has_edge_truth:
        return None
    return binary_auroc(role_record.edge_truth, role_record.edge_probabilities)


def example_motif_auprc(role_record) -> float | None:
    """Average precision for one unit (diagnostic)."""
    if not role_record.structural_active or not role_record.has_edge_truth:
        return None
    return binary_auprc(role_record.edge_truth, role_record.edge_probabilities)


def motif_auc(records, role: str) -> MetricValue:
    """Macro mean of per-example motif AUC: the headline form."""
    role_records = role_units(records, role)
    if not role_records:
        return not_applicable("no units for this role", role=role)
    if not any(r.structural_active for r in role_records):
        return not_applicable(
            "structural mask inactive for this role",
            role=role,
            role_state=role_records[0].role_state,
        )
    if not any(r.has_edge_truth for r in role_records):
        return not_applicable("dataset supplies no structural edge truth for this role", role=role)
    values = [example_motif_auc(r) for r in role_records]
    return macro_mean(values, detail={"role": role, "aggregation": "macro"})


def motif_auc_pooled(records, role: str) -> MetricValue:
    """AUC over the concatenation of all units' (truth, score) pairs.

    Diagnostic only: it weights units by edge count, which is why the macro
    form is the headline.
    """
    role_records = [
        r for r in role_units(records, role) if r.structural_active and r.has_edge_truth
    ]
    if not role_records:
        return not_applicable("no scorable units for this role", role=role)
    truth = np.concatenate([np.asarray(r.edge_truth, dtype=bool) for r in role_records])
    scores = np.concatenate(
        [np.asarray(r.edge_probabilities, dtype=np.float64) for r in role_records]
    )
    if truth.size == 0 or bool(truth.all()) or not bool(truth.any()):
        return not_applicable("pooled truth is single-class", role=role)
    return MetricValue(
        value=float(roc_auc_score(truth, scores)),
        n=len(role_records),
        n_defined=len(role_records),
        detail={"role": role, "aggregation": "pooled", "n_edges": int(truth.size)},
    )


def motif_auprc(records, role: str) -> MetricValue:
    """Macro mean of per-example average precision (diagnostic)."""
    role_records = role_units(records, role)
    if not any(r.structural_active and r.has_edge_truth for r in role_records):
        return not_applicable("no scorable units for this role", role=role)
    values = [example_motif_auprc(r) for r in role_records]
    return macro_mean(values, detail={"role": role, "aggregation": "macro"})


# ---------------------------------------------------------------------------
# Structural and feature retention
# ---------------------------------------------------------------------------
# Retention headline metrics (Phase 2).
#
# Structural and feature retention are separate metrics and are never combined;
# instance and prototype roles are reported separately and never averaged
# together.
#
#     R_E(G_i) = sum_e b_e / |E_i|        structural, unique undirected edges
#     R_X(i)   = sum_f b_f / F            feature, per-example mask vector
#
# Both are computed **per example** and then macro-averaged, so every example
# carries equal weight regardless of its size.  A role whose mask is inactive
# reports non-applicable, never ``0`` and never ``1``.
#
# Node-task target anchors are nodes, not edges, so they are structurally
# incapable of inflating ``R_E``.

def _example_structural_retention(role_record) -> float | None:
    if not role_record.structural_active:
        return None
    if role_record.num_edges <= 0:
        return None
    return float(role_record.edge_hard.sum()) / float(role_record.num_edges)


def _example_feature_retention(role_record) -> float | None:
    if not role_record.feature_active:
        return None
    if role_record.num_features <= 0:
        return None
    return float(role_record.feature_hard.sum()) / float(role_record.num_features)


def structural_retention(records, role: str) -> MetricValue:
    """Macro mean of ``R_E(G_i)`` over the role's evaluated units."""
    role_records = role_units(records, role)
    if not role_records:
        return not_applicable("no units for this role", role=role)
    if not any(r.structural_active for r in role_records):
        state = role_records[0].role_state
        return not_applicable(
            "structural mask inactive for this role", role=role, role_state=state
        )
    values = [_example_structural_retention(r) for r in role_records]
    return macro_mean(values, detail={"role": role, "kind": "structural"})


def feature_retention(records, role: str) -> MetricValue:
    """Macro mean of ``R_X(i)`` over the role's evaluated units."""
    role_records = role_units(records, role)
    if not role_records:
        return not_applicable("no units for this role", role=role)
    if not any(r.feature_active for r in role_records):
        state = role_records[0].feature_state
        return not_applicable(
            "feature mask inactive for this role", role=role, feature_state=state
        )
    values = [_example_feature_retention(r) for r in role_records]
    return macro_mean(values, detail={"role": role, "kind": "feature"})


def structural_retention_micro(records, role: str) -> MetricValue:
    """Edge-pooled retention ``sum_i sum_e b_e / sum_i |E_i|`` (diagnostic).

    Reported alongside the macro headline because the two differ whenever
    examples have different edge counts.
    """
    role_records = [r for r in role_units(records, role) if r.structural_active]
    if not role_records:
        return not_applicable("structural mask inactive for this role", role=role)
    retained = sum(float(r.edge_hard.sum()) for r in role_records)
    total = sum(float(r.num_edges) for r in role_records)
    if total <= 0:
        return not_applicable("no edges for this role", role=role)
    return MetricValue(
        value=retained / total,
        n=len(role_records),
        n_defined=len(role_records),
        detail={"role": role, "kind": "structural_micro"},
    )


def expected_structural_retention(records, role: str) -> MetricValue:
    """Macro mean of ``rho_p = mean_e p_e`` (diagnostic, soft mass)."""
    role_records = role_units(records, role)
    active = [r for r in role_records if r.structural_active]
    if not active:
        return not_applicable("structural mask inactive for this role", role=role)
    values: list[float | None] = []
    for record in role_records:
        if record.structural_active and record.num_edges > 0:
            values.append(float(record.edge_probabilities.mean()))
        else:
            values.append(None)
    return macro_mean(values, detail={"role": role, "kind": "expected"})


# ---------------------------------------------------------------------------
# Mask resolution
# ---------------------------------------------------------------------------
# Mask-resolution metrics (Phase 3, K1/B3).
#
# The Phase-2 structural masker degenerated into a per-graph on/off gate: every
# edge of a graph received the same probability, so expected retention could be
# driven anywhere by the retention loss while no edge-level rationale was being
# learned at all.  A motif AUC computed over a constant score vector is the
# ranking of floating-point round-off.
#
# The headline diagnostic is the mean WITHIN-GRAPH spread of the unique-edge
# probabilities:
#
#     R_r = mean_G [ sd_{e in G} ( p_e^(r) ) ] ,     r in { instance, prototype }
#
# ``R_r ~ 0`` is the signature of the collapse.  It is a mask-RESOLUTION
# measure, not a mask-SIZE measure: a healthy masker may hold mean retention
# almost constant (for example under a Bernoulli-KL prior pinned at ``r_t``)
# while completely reorganizing which edges carry the mass.
#
# Companion diagnostics, reported but never used as a hard gate:
#
# ``resolution_coverage``
#     fraction of graphs whose own ``sd_e(p_e)`` clears a small floor, which
#     separates "a few graphs carry all the variance" from "the masker resolves
#     edges broadly".
# ``probability_intermediacy``
#     fraction of edge probabilities strictly inside ``(0.05, 0.95)``.  A low
#     value means a confident, nearly binary mask, which is frequently the
#     DESIRED end state of a hard-edge rationale and is explicitly not a
#     failure.
#
# Padded edges are excluded everywhere; a unit with fewer than two edges has no
# defined spread and is reported as undefined rather than as zero.

RESOLUTION_FLOOR = 0.01

#: Bounds of the "intermediate" probability band.
INTERMEDIATE_LOW = 0.05
INTERMEDIATE_HIGH = 0.95


def example_mask_resolution(role_record) -> float | None:
    """Within-unit standard deviation of the unique-edge probabilities."""
    if not role_record.structural_active:
        return None
    probabilities = role_record.edge_probabilities
    if probabilities is None:
        return None
    values = np.asarray(probabilities, dtype=np.float64)
    if values.size < 2:
        # A single edge has no within-graph spread to measure.
        return None
    return float(values.std())


def example_probability_intermediacy(role_record) -> float | None:
    """Fraction of this unit's edge probabilities strictly inside the band."""
    if not role_record.structural_active:
        return None
    probabilities = role_record.edge_probabilities
    if probabilities is None:
        return None
    values = np.asarray(probabilities, dtype=np.float64)
    if values.size == 0:
        return None
    inside = (values > INTERMEDIATE_LOW) & (values < INTERMEDIATE_HIGH)
    return float(inside.mean())


def _guard(role_records: list, role: str) -> MetricValue | None:
    if not role_records:
        return not_applicable("no units for this role", role=role)
    if not any(r.structural_active for r in role_records):
        return not_applicable(
            "structural mask inactive for this role",
            role=role,
            role_state=role_records[0].role_state,
        )
    return None


def mask_resolution(records, role: str) -> MetricValue:
    """``R_r``: macro mean within-graph edge-probability spread."""
    role_records = role_units(records, role)
    guard = _guard(role_records, role)
    if guard is not None:
        return guard
    values = [example_mask_resolution(r) for r in role_records]
    return macro_mean(values, detail={"role": role, "aggregation": "macro", "statistic": "sd"})


def resolution_coverage(records, role: str, floor: float = RESOLUTION_FLOOR) -> MetricValue:
    """Fraction of units whose own edge-probability spread clears ``floor``."""
    role_records = role_units(records, role)
    guard = _guard(role_records, role)
    if guard is not None:
        return guard
    spreads = [example_mask_resolution(r) for r in role_records]
    defined = [value for value in spreads if value is not None]
    if not defined:
        return not_applicable("no unit has a defined within-graph spread", role=role)
    cleared = sum(1 for value in defined if value >= float(floor))
    return MetricValue(
        value=float(cleared) / float(len(defined)),
        n=len(spreads),
        n_defined=len(defined),
        detail={"role": role, "floor": float(floor)},
    )


def probability_intermediacy(records, role: str) -> MetricValue:
    """Macro mean fraction of edge probabilities inside the open band."""
    role_records = role_units(records, role)
    guard = _guard(role_records, role)
    if guard is not None:
        return guard
    values = [example_probability_intermediacy(r) for r in role_records]
    return macro_mean(
        values,
        detail={
            "role": role,
            "aggregation": "macro",
            "band": [INTERMEDIATE_LOW, INTERMEDIATE_HIGH],
        },
    )


# ---------------------------------------------------------------------------
# Feature-selection diagnostics
# ---------------------------------------------------------------------------
# Instance-conditioned sparse feature-selection metrics for spatial tasks.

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
