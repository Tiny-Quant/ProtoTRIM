"""Sparsity losses and schedules for ProtoTRIM."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from ..config import RetentionLossConfig, ScheduleConfig


def evaluate_schedule(schedule: ScheduleConfig, epoch: int) -> float:
    """Return the scheduled scalar value at one-based ``epoch``."""
    if epoch < 1:
        raise ValueError("epoch must be one-based")
    if schedule.type == "constant":
        return float(schedule.value)
    if schedule.type == "linear":
        start_epoch = int(schedule.start_epoch)
        end_epoch = int(schedule.end_epoch)
        start = float(schedule.start)
        end = float(schedule.end)
        if epoch <= start_epoch:
            return start
        if epoch >= end_epoch:
            return end
        t = (epoch - start_epoch) / max(end_epoch - start_epoch, 1)
        return start + t * (end - start)
    if schedule.type == "step":
        active = schedule.points[0]
        for point in schedule.points:
            if point["epoch"] > epoch:
                break
            active = point
        return float(active["value"])
    raise ValueError(f"unknown schedule type: {schedule.type!r}")


def probability_mass_loss(
    p: Tensor,
    valid_e: Tensor,
) -> Tensor:
    """Expected retained-edge fraction averaged per graph then per batch.

    ``p`` and ``valid_e`` are dense ``[G, U_max]``.
    """
    if p.shape != valid_e.shape:
        raise ValueError("p and valid_e must share a shape")
    mass = (p * valid_e).sum(dim=-1)
    count = valid_e.sum(dim=-1).clamp_min(1)
    return (mass / count).mean()


def bernoulli_kl_loss(
    p: Tensor,
    valid_e: Tensor,
    prior: float,
    eps: float = 1e-7,
) -> Tensor:
    """Per-edge Bernoulli KL ``D_KL(Bern(p_e) || Bern(r_t))`` averaged per graph.

    Acts on unperturbed probabilities ``p_e``.
    """
    if p.shape != valid_e.shape:
        raise ValueError("p and valid_e must share a shape")
    p = p.clamp(eps, 1.0 - eps)
    r = min(max(float(prior), eps), 1.0 - eps)
    kl = p * torch.log(p / r) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - r))
    return ((kl * valid_e).sum(dim=-1) / valid_e.sum(dim=-1).clamp_min(1)).mean()


def build_role_loss(
    config: RetentionLossConfig | None,
    epoch: int,
) -> tuple[Tensor | None, dict[str, Any]]:
    """Return a closure that computes the configured role loss at ``epoch``.

    Returns ``(callable, diagnostics)``.  The callable expects ``(p, valid_e)``
    and returns a scalar Tensor.
    """
    if config is None or config.type == "none":
        return None, {"type": "none", "weight": 0.0}

    weight = evaluate_schedule(config.weight, epoch)
    diagnostics: dict[str, Any] = {"type": config.type, "weight": weight}

    if config.type == "probability_mass":
        def loss_fn(p: Tensor, valid_e: Tensor) -> Tensor:
            return weight * probability_mass_loss(p, valid_e)
        return loss_fn, diagnostics

    if config.type == "bernoulli_kl":
        target = evaluate_schedule(config.target, epoch)
        diagnostics["target"] = target
        def loss_fn(p: Tensor, valid_e: Tensor) -> Tensor:
            return weight * bernoulli_kl_loss(p, valid_e, target)
        return loss_fn, diagnostics

    raise ValueError(f"unknown retention type: {config.type!r}")

# ---------------------------------------------------------------------------
# Prototype terms (formerly prototype_losses.py)
# ---------------------------------------------------------------------------

from torch.nn import functional as F


def _check_distance(distance: Tensor, labels: Tensor) -> tuple[int, int, int]:
    if distance.ndim != 3:
        raise ValueError(f"distance must be [B, C, K], got {tuple(distance.shape)}")
    batch, num_classes, k_per_class = distance.shape
    if int(labels.numel()) != batch:
        raise ValueError("labels must provide one class per example")
    return batch, num_classes, k_per_class


def clustering_loss(distance: Tensor, labels: Tensor) -> Tensor:
    """``(1/N) sum_i min_k d[i, y_i, k]``: be close to SOME own-class prototype."""
    batch, _, _ = _check_distance(distance, labels)
    rows = torch.arange(batch, device=distance.device)
    own = distance[rows, labels.reshape(-1).long()]        # [B, K]
    return own.min(dim=-1).values.mean()


def nearest_wrong_class_distance(distance: Tensor, labels: Tensor) -> Tensor:
    """``min_{c != y_i, k} d[i, c, k]`` per example, shape ``[B]``."""
    batch, num_classes, _ = _check_distance(distance, labels)
    if num_classes < 2:
        raise ValueError("nearest wrong-class distance needs at least two classes")
    index = labels.reshape(-1).long()
    other = distance.clone()
    rows = torch.arange(batch, device=distance.device)
    other[rows, index] = float("inf")
    return other.flatten(start_dim=1).min(dim=-1).values


def separation_loss(distance: Tensor, labels: Tensor, margin: float) -> Tensor:
    """Bounded margin hinge ``(1/N) sum_i [m_sep - min_{c != y_i,k} d_ick]_+``.

    Per example the loss lies in ``[0, m_sep]``; it is exactly zero, with
    exactly zero gradient, once the nearest wrong-class prototype is at least
    ``margin`` away.  ``margin`` is distance-geometry specific and must be
    supplied explicitly -- there is no default.
    """
    if not float(margin) > 0.0:
        raise ValueError(f"separation margin must be positive, got {margin}")
    _, num_classes, _ = _check_distance(distance, labels)
    if num_classes < 2:
        return distance.new_zeros(())
    nearest = nearest_wrong_class_distance(distance, labels)
    return torch.relu(float(margin) - nearest).mean()


def separation_within_margin_fraction(
    distance: Tensor, labels: Tensor, margin: float
) -> float:
    """Fraction of examples still inside the separation margin (diagnostic).

    Near 0 means the term is inert; near 1 means the margin is unreachable in
    this geometry and should be re-examined rather than up-weighted.
    """
    _, num_classes, _ = _check_distance(distance, labels)
    if num_classes < 2:
        return 0.0
    with torch.no_grad():
        nearest = nearest_wrong_class_distance(distance, labels)
        return float((nearest < float(margin)).to(torch.float32).mean())


def diversity_loss(
    prototype_readout: Tensor,
    slot_classes: Tensor,
    s_max: float,
) -> Tensor:
    """``sum_c sum_{k<l} relu(cos(z_ck, z_cl) - s_max)`` on pooled embeddings.

    ``prototype_readout`` is ``[P, D]`` in canonical class-major slot order;
    ``slot_classes`` is ``[P]``.  Only within-class pairs are penalised.
    """
    if prototype_readout.ndim != 2:
        raise ValueError("prototype_readout must be [P, D]")
    unit = F.normalize(prototype_readout, dim=-1, eps=1e-12)
    gram = unit @ unit.T
    classes = slot_classes.reshape(-1).long()
    same_class = classes[:, None] == classes[None, :]
    upper = torch.triu(torch.ones_like(same_class), diagonal=1).bool()
    pairs = same_class & upper
    if not bool(pairs.any()):
        return prototype_readout.new_zeros(())
    return torch.relu(gram[pairs] - float(s_max)).sum()


def pooled_embedding_distance(
    instance_readout: Tensor,
    prototype_readout: Tensor,
    num_classes: int,
    k_per_class: int,
) -> Tensor:
    """``[B, C, K]`` squared Euclidean distance on pooled readouts.

    Only used by the explicit ``distance_source: pooled_embedding`` escape
    hatch; the default is the active similarity geometry's own distance.
    """
    flat = torch.square(
        instance_readout[:, None, :] - prototype_readout[None, :, :]
    ).sum(dim=-1)
    return flat.view(int(flat.size(0)), int(num_classes), int(k_per_class))

