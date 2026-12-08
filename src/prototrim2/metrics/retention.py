"""Retention headline metrics (Phase 2).

Structural and feature retention are separate metrics and are never combined;
instance and prototype roles are reported separately and never averaged
together.

    R_E(G_i) = sum_e b_e / |E_i|        structural, unique undirected edges
    R_X(i)   = sum_f b_f / F            feature, per-example mask vector

Both are computed **per example** and then macro-averaged, so every example
carries equal weight regardless of its size.  A role whose mask is inactive
reports non-applicable, never ``0`` and never ``1``.

Node-task target anchors are nodes, not edges, so they are structurally
incapable of inflating ``R_E``.
"""

from __future__ import annotations

from .base import MetricValue, macro_mean, not_applicable


def _role_records(records, role: str) -> list:
    if role == "instance":
        return [example.instance for example in records.examples]
    if role == "prototype":
        return [prototype.rationale for prototype in records.prototypes]
    raise ValueError(f"unknown role {role!r}; expected 'instance' or 'prototype'")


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
    role_records = _role_records(records, role)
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
    role_records = _role_records(records, role)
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
    role_records = [r for r in _role_records(records, role) if r.structural_active]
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
    role_records = _role_records(records, role)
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
