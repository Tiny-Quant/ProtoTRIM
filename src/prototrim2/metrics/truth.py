"""Dataset ground-truth adapters for the metric layer (Phase 2).

Applicability is derived from what a :class:`DatasetBundle` **actually
contains**, never from its name.  A dataset without structural edge truth
simply does not support motif AUC, and the run-level assembler writes
non-applicable rather than attempting the metric or inventing a value.
"""

from __future__ import annotations

from typing import Any

#: Headline metric keys the applicability check can report.
ALWAYS_AVAILABLE = frozenset(
    {
        "accuracy",
        "balanced_accuracy",
        "retention_structural",
        "prototype_coverage",
        "prototype_representation_diversity",
        "prototype_usage_balance",
    }
)


def has_edge_truth(bundle: Any) -> bool:
    """True when the bundle supplies arc-level structural edge truth."""
    truth = getattr(bundle, "truth", None) or {}
    for record in truth.values():
        if isinstance(record, dict) and record.get("edge_truth") is not None:
            return True
    return False


def has_node_truth(bundle: Any) -> bool:
    truth = getattr(bundle, "truth", None) or {}
    for record in truth.values():
        if isinstance(record, dict) and record.get("node_truth") is not None:
            return True
    return False


def noise_feature_indices(bundle: Any) -> tuple[int, ...] | None:
    """Known nuisance/noise feature channels, or ``None`` when undeclared."""
    metadata = getattr(bundle, "metadata", None) or {}
    declared = metadata.get("noise_feature_indices")
    if declared is None:
        return None
    return tuple(int(index) for index in declared)


def subtype_labels(bundle: Any) -> dict[str, str] | None:
    """Per-example simulator subtype labels, or ``None`` when undeclared.

    The spatial simulation records the latent niche subtype (interior /
    island / interface / mixed) as example metadata.  It is never an input to
    the model; it exists so a post-hoc diagnostic can ask whether prototypes
    align with known structure.
    """
    metadata = getattr(bundle, "example_metadata", None) or {}
    labels = {
        graph_id: str(payload["niche"])
        for graph_id, payload in metadata.items()
        if isinstance(payload, dict) and payload.get("niche") is not None
    }
    return labels or None


def dataset_supports(bundle: Any) -> frozenset[str]:
    """Which headline metrics this bundle can support, from its own fields."""
    supported = set(ALWAYS_AVAILABLE)
    if has_edge_truth(bundle):
        supported.add("motif_auc")
    return frozenset(supported)


def dataset_diagnostics_supported(bundle: Any) -> frozenset[str]:
    """Which dataset-specific diagnostics this bundle can support."""
    supported: set[str] = set()
    if subtype_labels(bundle) is not None:
        supported.add("semantic_specialization")
    if noise_feature_indices(bundle) is not None:
        supported.add("noise_feature_rejection")
    return frozenset(supported)
