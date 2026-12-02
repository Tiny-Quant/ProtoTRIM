"""Similarity-only score aggregation for ProtoTRIM2 (plan C7/C20).

Three aggregators map the prototype similarity grid ``s in R^{B x C x K}`` to
class scores ``S in R^{B x C}``:

    mean          S_ic = (1/|K_ic|) sum_{k in K_ic} s_ick        (no parameters)
    nonnegative   S_ic = beta_c + sum_{k in K_ic} softplus(a_ck) s_ick
    normalized    S_ic = beta_c + sum_{k in K_ic} w^(i)_ck s_ick,
                  w^(i) = softmax_k(a_ck) renormalised over K_ic

``K_ic`` is the set of *participating* slots.  Self-match exclusion is a
boolean ``[B, C, K]`` mask derived solely from parent identity and is applied
HERE, by removing slots from the aggregation (plan C7).  No sentinel value is
ever written into the similarity or distance tensors, so the semantics are
independent of the similarity geometry.

Empty participation (reachable only at ``k_per_class == 1`` with training-time
exclusion active):

    mean                      S_ic = 0      (mean has no bias)
    nonnegative/normalized    S_ic = beta_c

No prediction head may consume anything but prototype similarities.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PredictionOutput:
    """Exact additive decomposition of the prediction.

    ``weights`` is ``[C, K]`` when the aggregator's weights are shared across
    the batch, and ``[B, C, K]`` when exclusion makes them example-dependent.
    ``attribution`` is always ``[B, C, K]`` and is exactly zero on excluded
    slots, so the exclusion is visible in the decomposition.
    """

    weights: Tensor
    attribution: Tensor
    class_scores: Tensor
    probabilities: Tensor
    predictions: Tensor


def softplus_inverse(value: float) -> float:
    """Return ``alpha`` such that ``softplus(alpha) == value``."""
    if value <= 0:
        raise ValueError(f"softplus_inverse requires a positive value, got {value}")
    return float(torch.log(torch.expm1(torch.tensor(float(value), dtype=torch.float64))).item())


def _check_shape(similarities: Tensor, num_classes: int, k_per_class: int) -> None:
    expected = (similarities.size(0), num_classes, k_per_class)
    if tuple(similarities.shape) != expected:
        raise ValueError(f"expected similarities {expected}, got {tuple(similarities.shape)}")


def _participation(similarities: Tensor, exclude: Tensor | None) -> Tensor:
    """``[B, C, K]`` float indicator of participating slots."""
    if exclude is None:
        return torch.ones_like(similarities)
    if exclude.shape != similarities.shape:
        raise ValueError(
            f"exclude must have shape {tuple(similarities.shape)}, got {tuple(exclude.shape)}"
        )
    return (~exclude.bool()).to(similarities.dtype)


def _finish(attribution: Tensor, bias: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
    scores = attribution.sum(dim=-1)
    if bias is not None:
        scores = bias[None, :] + scores
    probabilities = torch.softmax(scores, dim=-1)
    return scores, probabilities, probabilities.argmax(dim=-1)


class MeanAggregator(nn.Module):
    """``S_ic = mean over participating k of s_ick``.  Parameter-free.

    There is deliberately no bias: this is the fixed aggregation baseline, so
    an all-excluded class contributes exactly ``0``.
    """

    aggregation = "mean"

    def __init__(self, num_classes: int, k_per_class: int) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.k_per_class = int(k_per_class)

    def forward(self, similarities: Tensor, exclude: Tensor | None = None) -> PredictionOutput:
        _check_shape(similarities, self.num_classes, self.k_per_class)
        keep = _participation(similarities, exclude)
        count = keep.sum(dim=-1, keepdim=True)
        # Empty participation -> contribution 0 (not NaN).
        weights = keep / count.clamp_min(1.0)
        attribution = weights * similarities
        scores, probabilities, predictions = _finish(attribution, None)
        return PredictionOutput(weights, attribution, scores, probabilities, predictions)


class LearnedNonnegativeLinearPredictor(nn.Module):
    """``S_ic = beta_c + sum_k softplus(alpha_ck) s_ick``, ``w >= 0``.

    Initialization sets ``w_ck = 1/K`` and ``beta_c = 0``, so the initial class
    score equals the simple mean prototype similarity.
    """

    aggregation = "nonnegative"

    def __init__(self, num_classes: int, k_per_class: int) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.k_per_class = int(k_per_class)
        initial = softplus_inverse(1.0 / self.k_per_class)
        self.alpha = nn.Parameter(torch.full((self.num_classes, self.k_per_class), initial))
        self.bias = nn.Parameter(torch.zeros(self.num_classes))

    def forward(self, similarities: Tensor, exclude: Tensor | None = None) -> PredictionOutput:
        _check_shape(similarities, self.num_classes, self.k_per_class)
        weights = F.softplus(self.alpha)
        keep = _participation(similarities, exclude)
        # Dropping an excluded term from the sum is algebraically identical to
        # the historical masked_fill(s, 0.0), so the cosine + nonnegative path
        # is unchanged bit-for-bit.
        attribution = weights[None, :, :] * similarities * keep
        scores, probabilities, predictions = _finish(attribution, self.bias)
        effective = weights[None, :, :] * keep if exclude is not None else weights
        return PredictionOutput(effective, attribution, scores, probabilities, predictions)


class NormalizedWeightAggregator(nn.Module):
    """``S_ic = beta_c + sum_k w_ck s_ick`` with ``w_c = softmax_k(alpha_c)``.

    Under exclusion the softmax is renormalised over the participating slots,
    so the surviving weights still sum to one.  Initialization ``alpha = 0``
    gives ``w = 1/K``, identical to ``mean`` up to the bias.
    """

    aggregation = "normalized"

    def __init__(self, num_classes: int, k_per_class: int) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.k_per_class = int(k_per_class)
        self.alpha = nn.Parameter(torch.zeros(self.num_classes, self.k_per_class))
        self.bias = nn.Parameter(torch.zeros(self.num_classes))

    def forward(self, similarities: Tensor, exclude: Tensor | None = None) -> PredictionOutput:
        _check_shape(similarities, self.num_classes, self.k_per_class)
        if exclude is None:
            weights = torch.softmax(self.alpha, dim=-1)
            attribution = weights[None, :, :] * similarities
            scores, probabilities, predictions = _finish(attribution, self.bias)
            return PredictionOutput(weights, attribution, scores, probabilities, predictions)
        keep = _participation(similarities, exclude)
        masked = self.alpha[None, :, :].expand_as(similarities).masked_fill(
            keep == 0, float("-inf")
        )
        # All-excluded rows would give an all--inf softmax; force weight 0 so
        # the class contributes exactly its bias.
        empty = keep.sum(dim=-1, keepdim=True) == 0
        weights = torch.softmax(masked, dim=-1)
        weights = torch.where(empty.expand_as(weights), torch.zeros_like(weights), weights)
        weights = torch.nan_to_num(weights, nan=0.0)
        attribution = weights * similarities * keep
        scores, probabilities, predictions = _finish(attribution, self.bias)
        return PredictionOutput(weights, attribution, scores, probabilities, predictions)


AGGREGATORS = {
    "mean": MeanAggregator,
    "nonnegative": LearnedNonnegativeLinearPredictor,
    "normalized": NormalizedWeightAggregator,
}


def build_aggregator(kind: str, num_classes: int, k_per_class: int) -> nn.Module:
    """Instantiate the configured aggregator (plan C20)."""
    if kind not in AGGREGATORS:
        raise ValueError(f"unknown aggregation type: {kind!r}")
    return AGGREGATORS[kind](num_classes, k_per_class)
