"""Composition of the ProtoTRIM2 training objective.

The objective is a weighted sum of independently enabled terms:

    L = ce_weight * CE
      + L_ret^I + L_ret^P                 (structural retention, per role)
      + L_feat^I + L_feat^P               (feature-selection expected L0)
      + L_clst + L_sep + L_div            (prototype terms)

Every retention and prototype term carries its own weight schedule, evaluated
at the current epoch; a disabled term is not computed at all.  This module is
the single place where the terms are composed, so a new loss needs only a
configuration field, a term here, and a focused test -- the trainer does not
need another branch.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from ..config import FeatureSelectionConfig
from .losses import (
    build_role_loss,
    clustering_loss,
    diversity_loss,
    evaluate_schedule,
    separation_loss,
    separation_within_margin_fraction,
)
from .similarity import task_readout


@dataclass(frozen=True)
class ObjectiveResult:
    """A differentiable total loss with its named scalar components.

    ``components`` holds the detached per-term values for logging (the same
    names the training history records today).  ``diagnostics`` holds the
    non-loss metadata (weights, margins, schedules, retention details).
    """

    total: Tensor
    components: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def compute_objective(
    detailed: dict[str, Any],
    labels: Tensor,
    objective: Mapping[str, Any],
    *,
    feature_selection: FeatureSelectionConfig,
    task: str,
    slot_classes: Sequence[int] | None,
    epoch: int,
    collect_diagnostics: bool = True,
) -> ObjectiveResult:
    """Compose the stage objective from one detailed forward pass.

    ``detailed`` is the output of ``ProtoTRIM2.forward_detailed``; ``labels``
    are the integer class targets; ``objective`` is the effective stage
    objective mapping (``StageSpec.objective``).
    """
    prediction = detailed["prediction"]
    mask_outputs = detailed["mask_outputs"]

    components: dict[str, float] = {}
    diagnostics: dict[str, Any] = {}

    def add(name: str, value: Tensor) -> None:
        nonlocal total
        total = total + value
        if collect_diagnostics:
            components[name] = float(value.detach())

    # --- classification --------------------------------------------------
    ce = F.cross_entropy(prediction.class_scores, labels)
    total = float(objective.get("ce_weight", 1.0)) * ce
    if collect_diagnostics:
        components["ce"] = float(ce.detach())

    # --- structural retention --------------------------------------------
    for role in ("instance", "prototype"):
        retention = objective.get(role)
        if retention is None or retention.type == "none":
            continue
        mask = mask_outputs.get(role)
        if not mask or not mask.get("active"):
            continue
        loss_fn, loss_diag = build_role_loss(retention, epoch)
        pair_masks = mask.get("pair_masks")
        probabilities = pair_masks["p"].flatten(0, 1) if pair_masks is not None else mask["p"]
        valid_edges = (
            pair_masks["valid_e"].flatten(0, 1) if pair_masks is not None else mask["valid_e"]
        )
        add(f"{role}_loss", loss_fn(probabilities, valid_edges))
        if collect_diagnostics:
            diagnostics[f"{role}_loss_diag"] = loss_diag

    # --- target-conditioned feature expected L0 ---------------------------
    if feature_selection.enabled:
        feature_terms: dict[str, Tensor] = {}
        for role in ("instance", "prototype"):
            feature = (mask_outputs.get(role) or {}).get("feature")
            if feature is not None:
                feature_terms[role] = feature.expected_l0.mean() / float(
                    feature.logits.size(-1)
                )
        zero = total.new_zeros(())
        instance_term = feature_terms.get("instance", zero)
        prototype_term = feature_terms.get("prototype", zero)
        feature_loss = float(feature_selection.regularization_weight) * (
            float(feature_selection.instance_weight) * instance_term
            + float(feature_selection.prototype_weight) * prototype_term
        )
        add("feature_l0_loss", feature_loss)
        if collect_diagnostics:
            diagnostics["instance_feature_retention"] = float(instance_term.detach())
            diagnostics["prototype_feature_retention"] = float(prototype_term.detach())

    # --- ProtGNN-style prototype terms ------------------------------------
    terms = objective.get("prototype_terms")
    if terms is not None:
        # Clustering and separation consume the ACTIVE similarity distance --
        # the same tensor the prediction score was derived from.
        distance = detailed["similarity"].distance
        if collect_diagnostics:
            diagnostics["prototype_distance_source"] = terms.distance_source

        clustering = terms.clustering
        if clustering is not None and clustering.weight is not None:
            weight = evaluate_schedule(clustering.weight, epoch)
            if weight != 0.0:
                add("clustering_loss", weight * clustering_loss(distance, labels))
                if collect_diagnostics:
                    diagnostics["clustering_weight"] = weight

        separation = terms.separation
        if separation is not None and separation.weight is not None:
            weight = evaluate_schedule(separation.weight, epoch)
            if weight != 0.0:
                margin = float(separation.margin)
                add("separation_loss", weight * separation_loss(distance, labels, margin))
                if collect_diagnostics:
                    diagnostics["separation_weight"] = weight
                    diagnostics["separation_margin"] = margin
                    diagnostics["separation_within_margin_fraction"] = (
                        separation_within_margin_fraction(distance, labels, margin)
                    )

        diversity = terms.diversity
        if diversity is not None and diversity.weight is not None:
            weight = evaluate_schedule(diversity.weight, epoch)
            if weight != 0.0 and slot_classes is not None:
                classes = torch.tensor(
                    slot_classes,
                    dtype=torch.long,
                    device=detailed["prototype_encoding"].node_embeddings.device,
                )
                prototype_readouts = task_readout(detailed["prototype_view"], task)
                add(
                    "diversity_loss",
                    weight * diversity_loss(prototype_readouts, classes, diversity.s_max),
                )
                if collect_diagnostics:
                    diagnostics["diversity_weight"] = weight

    return ObjectiveResult(total=total, components=components, diagnostics=diagnostics)
