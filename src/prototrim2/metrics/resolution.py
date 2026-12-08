"""Mask-resolution metrics (Phase 3, K1/B3).

The Phase-2 structural masker degenerated into a per-graph on/off gate: every
edge of a graph received the same probability, so expected retention could be
driven anywhere by the retention loss while no edge-level rationale was being
learned at all.  A motif AUC computed over a constant score vector is the
ranking of floating-point round-off.

The headline diagnostic is the mean WITHIN-GRAPH spread of the unique-edge
probabilities:

    R_r = mean_G [ sd_{e in G} ( p_e^(r) ) ] ,     r in { instance, prototype }

``R_r ~ 0`` is the signature of the collapse.  It is a mask-RESOLUTION
measure, not a mask-SIZE measure: a healthy masker may hold mean retention
almost constant (for example under a Bernoulli-KL prior pinned at ``r_t``)
while completely reorganizing which edges carry the mass.

Companion diagnostics, reported but never used as a hard gate:

``resolution_coverage``
    fraction of graphs whose own ``sd_e(p_e)`` clears a small floor, which
    separates "a few graphs carry all the variance" from "the masker resolves
    edges broadly".
``probability_intermediacy``
    fraction of edge probabilities strictly inside ``(0.05, 0.95)``.  A low
    value means a confident, nearly binary mask, which is frequently the
    DESIRED end state of a hard-edge rationale and is explicitly not a
    failure.

Padded edges are excluded everywhere; a unit with fewer than two edges has no
defined spread and is reported as undefined rather than as zero.
"""

from __future__ import annotations

import numpy as np

from .base import MetricValue, macro_mean, not_applicable

#: Per-graph spread floor used by ``resolution_coverage``.  This is a
#: reporting threshold only; the production rejection threshold ``theta_R``
#: is frozen from the Gate A0 evidence and lives in the search protocol.
RESOLUTION_FLOOR = 0.01

#: Bounds of the "intermediate" probability band.
INTERMEDIATE_LOW = 0.05
INTERMEDIATE_HIGH = 0.95


def _role_records(records, role: str) -> list:
    """Instance examples or real prototype-parent rationale units."""
    if role == "instance":
        return [example.instance for example in records.examples]
    if role == "prototype":
        return [prototype.rationale for prototype in records.prototypes]
    raise ValueError(f"unknown role {role!r}; expected 'instance' or 'prototype'")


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
    role_records = _role_records(records, role)
    guard = _guard(role_records, role)
    if guard is not None:
        return guard
    values = [example_mask_resolution(r) for r in role_records]
    return macro_mean(values, detail={"role": role, "aggregation": "macro", "statistic": "sd"})


def resolution_coverage(records, role: str, floor: float = RESOLUTION_FLOOR) -> MetricValue:
    """Fraction of units whose own edge-probability spread clears ``floor``."""
    role_records = _role_records(records, role)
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
    role_records = _role_records(records, role)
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


def resolution_distribution(records, role: str) -> list[float]:
    """Per-unit within-graph spreads, for histograms and threshold freezing."""
    return [
        value
        for value in (example_mask_resolution(r) for r in _role_records(records, role))
        if value is not None
    ]
