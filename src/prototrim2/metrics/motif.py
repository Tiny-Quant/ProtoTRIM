"""Motif AUC headline metric (Phase 2).

Continuous unique-undirected-edge rationale probabilities scored against the
dataset's structural edge truth:

    AUC_i^(r) = ROC-AUC( {t_e}_{e in E_i}, {p_e^(r)}_{e in E_i} )

The score is always the **probability** ``p_e``, never the hard mask and never
a re-thresholded quantity.  Truth is the dataset's arc-level ``edge_truth``
already collapsed onto unique undirected edges by OR (see
``records.collapse_arc_truth``) -- the only correct mapping, since both
reciprocal PyG arcs share one rationale variable.

Per-example AUC is **undefined** when the truth is single-class (all motif or
no motif) or the example has no edges.  Run level is the macro mean over
defined examples: examples differ in edge count, and pooling would weight
large graphs more heavily.  The pooled value is kept as a labelled diagnostic.

Instance and prototype roles are reported separately and never averaged.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .base import MetricValue, macro_mean, not_applicable


def _role_records(records, role: str) -> list:
    if role == "instance":
        return [example.instance for example in records.examples]
    if role == "prototype":
        return [prototype.rationale for prototype in records.prototypes]
    raise ValueError(f"unknown role {role!r}; expected 'instance' or 'prototype'")


def example_motif_auc(role_record) -> float | None:
    """ROC-AUC for one unit, or ``None`` when undefined."""
    if not role_record.structural_active or not role_record.has_edge_truth:
        return None
    truth = np.asarray(role_record.edge_truth, dtype=bool)
    scores = np.asarray(role_record.edge_probabilities, dtype=np.float64)
    if truth.size == 0 or scores.size != truth.size:
        return None
    if bool(truth.all()) or not bool(truth.any()):
        # Single-class truth: ROC-AUC is undefined, not 0.5 and not 0.
        return None
    return float(roc_auc_score(truth, scores))


def example_motif_auprc(role_record) -> float | None:
    """Average precision for one unit (diagnostic)."""
    if not role_record.structural_active or not role_record.has_edge_truth:
        return None
    truth = np.asarray(role_record.edge_truth, dtype=bool)
    scores = np.asarray(role_record.edge_probabilities, dtype=np.float64)
    if truth.size == 0 or bool(truth.all()) or not bool(truth.any()):
        return None
    return float(average_precision_score(truth, scores))


def motif_auc(records, role: str) -> MetricValue:
    """Macro mean of per-example motif AUC: the headline form."""
    role_records = _role_records(records, role)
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
        r for r in _role_records(records, role) if r.structural_active and r.has_edge_truth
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
    role_records = _role_records(records, role)
    if not any(r.structural_active and r.has_edge_truth for r in role_records):
        return not_applicable("no scorable units for this role", role=role)
    values = [example_motif_auprc(r) for r in role_records]
    return macro_mean(values, detail={"role": role, "aggregation": "macro"})
