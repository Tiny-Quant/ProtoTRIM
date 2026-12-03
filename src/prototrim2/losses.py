"""Sparsity losses and schedules for ProtoTRIM."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .config import RetentionLossConfig, ScheduleConfig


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
