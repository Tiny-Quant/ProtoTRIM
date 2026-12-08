"""Pure metric mathematics for ProtoTRIM2 Phase 2.

Every function here consumes canonical records and returns numbers.  Nothing
in this package imports a model, a trainer, a dataset adapter or torch, which
is what makes each metric hand-reconstructable from synthetic records.
"""

from __future__ import annotations

from .base import MetricValue, macro_mean, not_applicable, sample_std
from .motif import (
    example_motif_auc,
    motif_auc,
    motif_auc_pooled,
    motif_auprc,
)
from .prediction import accuracy, balanced_accuracy
from .prototypes import (
    assignments_by_class,
    coverage_by_similarity,
    prototype_coverage,
    prototype_representation_diversity,
    prototype_usage_balance,
    unused_slots,
    usage_histogram,
)
from .retention import (
    expected_structural_retention,
    feature_retention,
    structural_retention,
    structural_retention_micro,
)
from .run import (
    HEADLINE_KEYS,
    build_metrics_payload,
    generic_diagnostics,
    headline_metrics,
    headline_scalars,
)
from .truth import (
    dataset_diagnostics_supported,
    dataset_supports,
    has_edge_truth,
    noise_feature_indices,
    subtype_labels,
)

__all__ = [
    "HEADLINE_KEYS",
    "MetricValue",
    "accuracy",
    "assignments_by_class",
    "balanced_accuracy",
    "build_metrics_payload",
    "coverage_by_similarity",
    "dataset_diagnostics_supported",
    "dataset_supports",
    "example_motif_auc",
    "expected_structural_retention",
    "feature_retention",
    "generic_diagnostics",
    "has_edge_truth",
    "headline_metrics",
    "headline_scalars",
    "macro_mean",
    "motif_auc",
    "motif_auc_pooled",
    "motif_auprc",
    "noise_feature_indices",
    "not_applicable",
    "prototype_coverage",
    "prototype_representation_diversity",
    "prototype_usage_balance",
    "sample_std",
    "structural_retention",
    "structural_retention_micro",
    "subtype_labels",
    "unused_slots",
    "usage_histogram",
]
