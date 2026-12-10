"""Run-level metric assembly for one atomic run (Phase 2).

Produces the ``metrics.json`` payload, which separates three tiers:

``headline``
    The six frozen headline metrics.  Nothing is added to this set.
``diagnostics``
    Generic, dataset-independent extras (pooled motif AUC, micro retention,
    expected retention, similarity-derived coverage, unused slots).
``dataset_diagnostics``
    Dataset-specific quantities, owned by ``prototrim2.diagnostics``.

Non-applicable quantities are ``null`` with a recorded reason and definedness
counts.  They are never encoded as ``0``.
"""

from __future__ import annotations

from typing import Any

from . import prediction, prototypes, rationale

ROLES = ("instance", "prototype")

#: The frozen headline set.  Phase 2 does not extend this.
HEADLINE_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "motif_auc",
    "retention",
    "prototype_coverage",
    "prototype_structure",
)


def _roles(fn, records) -> dict[str, Any]:
    return {role: fn(records, role).to_payload() for role in ROLES}


def headline_metrics(records) -> dict[str, Any]:
    """The six headline metrics for one atomic run."""
    return {
        "accuracy": prediction.accuracy(records).to_payload(),
        "balanced_accuracy": prediction.balanced_accuracy(records).to_payload(),
        "motif_auc": _roles(rationale.motif_auc, records),
        "retention": {
            role: {
                "structural": rationale.structural_retention(records, role).to_payload(),
                "feature": rationale.feature_retention(records, role).to_payload(),
            }
            for role in ROLES
        },
        "prototype_coverage": prototypes.prototype_coverage(records).to_payload(),
        # One headline FAMILY with two generic members.  The entropy statistic
        # is usage BALANCE, not semantic specialization: four prototypes used
        # equally on indistinguishable data would score 1.0.
        "prototype_structure": {
            "representation_diversity": prototypes.prototype_representation_diversity(
                records
            ).to_payload(),
            "usage_balance": prototypes.prototype_usage_balance(records).to_payload(),
        },
    }


def generic_diagnostics(records) -> dict[str, Any]:
    """Dataset-independent extras that are deliberately not headline."""
    return {
        "motif_auc_pooled": _roles(rationale.motif_auc_pooled, records),
        "motif_auprc": _roles(rationale.motif_auprc, records),
        "retention_micro": _roles(rationale.structural_retention_micro, records),
        "retention_expected": _roles(rationale.expected_structural_retention, records),
        "coverage_by_similarity": prototypes.coverage_by_similarity(records).to_payload(),
        "unused_slots": prototypes.unused_slots(records),
        # Phase-3 mask-RESOLUTION diagnostics.  ``mask_resolution`` is the
        # within-graph edge-probability spread that detects a masker which
        # has collapsed into a per-graph on/off gate; the other two are
        # reported context and are never used as a rejection rule.
        "mask_resolution": _roles(rationale.mask_resolution, records),
        "resolution_coverage": _roles(rationale.resolution_coverage, records),
        "probability_intermediacy": _roles(rationale.probability_intermediacy, records),
        "feature_selection": rationale.feature_selection_diagnostics(records),
    }


def build_metrics_payload(
    records,
    *,
    supported: frozenset[str] | None = None,
    dataset_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the complete ``metrics.json`` payload for one atomic run."""
    return {
        "schema_version": "prototrim2.six_step_v1.metrics.v2",
        "run_id": records.run_id,
        "split_id": records.split_id,
        "experiment_signature": records.experiment_signature,
        "training_seed": int(records.training_seed),
        "dataset": records.dataset,
        "task": records.task,
        "partition": records.partition,
        "state": "".join("F" if v == "full" else "M" for v in records.state),
        "feature_state": "".join("F" if v == "full" else "M" for v in records.feature_state),
        "n_examples": len(records.examples),
        "n_prototype_slots": len(records.prototypes),
        "num_classes": int(records.num_classes),
        "k_per_class": int(records.k_per_class),
        "supported_metrics": sorted(supported) if supported is not None else None,
        "headline": headline_metrics(records),
        "diagnostics": generic_diagnostics(records),
        "dataset_diagnostics": dataset_diagnostics or {},
    }



