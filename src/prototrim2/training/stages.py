"""Declarative training stages for ProtoTRIM2 Phase 2."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..config import (
    TRAINABLE_GROUPS,
    BatchNormConfig,
    EncoderTrainabilityConfig,
    StageConfig,
)


@dataclass(frozen=True)
class EncoderTrainability:
    mode: str
    last_n: int
    indices: tuple[int, ...]
    lr_scale: float

    @classmethod
    def from_config(cls, cfg: EncoderTrainabilityConfig) -> EncoderTrainability:
        return cls(
            mode=cfg.mode,
            last_n=cfg.last_n,
            indices=cfg.indices,
            lr_scale=cfg.lr_scale,
        )

    def layer_indices(self, layer_count: int) -> tuple[int, ...]:
        if self.mode == "frozen":
            return ()
        if self.mode == "all":
            return tuple(range(layer_count))
        if self.mode == "last_n":
            if self.last_n > layer_count:
                raise ValueError("encoder.last_n exceeds the encoder layer count")
            return tuple(range(layer_count - self.last_n, layer_count))
        if self.mode == "indices":
            if any(idx < 0 or idx >= layer_count for idx in self.indices):
                raise ValueError("encoder.indices contains an out-of-range layer")
            return tuple(sorted(set(self.indices)))
        raise ValueError(f"unknown encoder mode: {self.mode!r}")


@dataclass(frozen=True)
class BatchNormMode:
    affine_train: bool
    stats_train: bool

    @classmethod
    def from_config(cls, cfg: BatchNormConfig) -> BatchNormMode:
        return cls(
            affine_train=(cfg.affine == "train"),
            stats_train=(cfg.stats == "train"),
        )


@dataclass(frozen=True)
class StageSpec:
    """Resolved full-vs-rationale stage and trainability semantics."""

    stage_id: str
    instance_mask: str
    prototype_mask: str
    epochs: int
    trainable: dict[str, bool]
    context_encoder: EncoderTrainability
    rationale_encoder: EncoderTrainability
    context_batch_norm: BatchNormMode
    rationale_batch_norm: BatchNormMode
    objective: dict[str, Any]
    optimizer: dict[str, Any]
    checkpoint: dict[str, Any]
    lr_scale: dict[str, float] = field(default_factory=dict)

    @property
    def state(self) -> tuple[str, str]:
        return (self.instance_mask, self.prototype_mask)

    @classmethod
    def from_config(cls, cfg: StageConfig) -> StageSpec:
        objective: dict[str, Any] = {
            "ce_weight": float(cfg.objective.ce_weight),
            "instance": cfg.objective.instance.retention,
            "prototype": cfg.objective.prototype.retention,
            "prototype_terms": cfg.objective.prototype_terms,
        }
        optimizer: dict[str, Any] = {}
        if cfg.optimizer.type is not None:
            optimizer["type"] = cfg.optimizer.type
        if cfg.optimizer.learning_rate is not None:
            optimizer["learning_rate"] = float(cfg.optimizer.learning_rate)
        if cfg.optimizer.weight_decay is not None:
            optimizer["weight_decay"] = float(cfg.optimizer.weight_decay)
        if cfg.optimizer.scheduler is not None:
            optimizer["scheduler"] = {
                "step_size": cfg.optimizer.scheduler.step_size,
                "gamma": cfg.optimizer.scheduler.gamma,
                "step_mode": cfg.optimizer.scheduler.step_mode,
            }
        return cls(
            stage_id=cfg.stage_id,
            instance_mask=cfg.instance_mask,
            prototype_mask=cfg.prototype_mask,
            epochs=int(cfg.epochs),
            trainable={name: bool(getattr(cfg.trainable, name)) for name in TRAINABLE_GROUPS},
            lr_scale={name: float(getattr(cfg.lr_scale, name)) for name in TRAINABLE_GROUPS},
            context_encoder=EncoderTrainability.from_config(cfg.context_encoder),
            rationale_encoder=EncoderTrainability.from_config(cfg.rationale_encoder),
            context_batch_norm=BatchNormMode.from_config(cfg.context_batch_norm),
            rationale_batch_norm=BatchNormMode.from_config(cfg.rationale_batch_norm),
            objective=objective,
            optimizer=optimizer,
            checkpoint={
                "predictive_metric": cfg.checkpoint.predictive_metric,
                "selection_metric": cfg.checkpoint.selection_metric,
                "predictive_mode": cfg.checkpoint.predictive_mode,
                "selection_mode": cfg.checkpoint.selection_mode,
                "predictive_tolerance": cfg.checkpoint.predictive_tolerance,
            },
        )


def load_stage_specs(config: Any) -> tuple[StageSpec, ...]:
    stages = getattr(config.training, "stages", None)
    if not stages:
        raise ValueError("training.stages must be non-empty")
    specs = tuple(StageSpec.from_config(s) for s in stages)
    if len({s.stage_id for s in specs}) != len(specs):
        raise ValueError("stage IDs must be unique")
    return specs


def select_stage_epoch_with_status(
    history: list[dict[str, Any]], checkpoint: dict[str, Any]
) -> tuple[int, str]:
    """Select one validation checkpoint and report how the selection went.

    Sequence: predictive-quality band -> selection-metric optimization ->
    deterministic tie break (higher predictive metric, then earliest epoch).

    The canonical Phase-3 rule is

        1. maximize validation_balanced_accuracy
        2. among exact ties, minimize validation_ce
        3. among remaining ties, take the earliest epoch

    Returned status is one of:

    ``ok``                  every epoch supplied finite metrics
    ``partial_nonfinite``   some epochs were dropped for non-finite metrics

    A metric NAME that is absent from the history is a configuration error and
    raises; so does a history in which no epoch has finite metrics.  Neither
    may be silently downgraded to "use the last epoch".
    """
    if not history:
        raise ValueError("cannot select a checkpoint from empty history")

    # Defaults mirror CheckpointConfig exactly; the resolved config always
    # supplies every key, so these are a single consistent fallback.
    predictive = checkpoint.get("predictive_metric", "validation_balanced_accuracy")
    selection = checkpoint.get("selection_metric", "validation_balanced_accuracy")
    predictive_mode = checkpoint.get("predictive_mode", "max")
    selection_mode = checkpoint.get("selection_mode", "max")
    tolerance = float(checkpoint.get("predictive_tolerance", 0.0))

    # A missing metric NAME is a configuration error (there is no whitelist on
    # selection_metric, so a typo would otherwise be silent) and must fail the
    # run rather than degrade the checkpoint rule.
    for name in (predictive, selection):
        for row in history:
            if name not in row:
                raise ValueError(f"checkpoint history is missing metric: {name}")

    def _finite(row: dict[str, Any]) -> bool:
        return all(math.isfinite(float(row[name])) for name in (predictive, selection))

    eligible = [row for row in history if _finite(row)]
    if not eligible:
        raise ValueError(
            "every epoch has a non-finite checkpoint metric "
            f"({predictive!r} / {selection!r}); cannot select a checkpoint"
        )
    status = "ok" if len(eligible) == len(history) else "partial_nonfinite"

    def _metric(row: dict[str, Any], name: str) -> float:
        return float(row[name])

    if predictive_mode == "max":
        best_predictive = max(_metric(row, predictive) for row in eligible)
        admissible = [
            row for row in eligible if _metric(row, predictive) >= best_predictive - tolerance
        ]
    else:
        best_predictive = min(_metric(row, predictive) for row in eligible)
        admissible = [
            row for row in eligible if _metric(row, predictive) <= best_predictive + tolerance
        ]

    select_descending = selection_mode == "max"
    predictive_descending = predictive_mode == "max"
    epoch = int(
        sorted(
            admissible,
            key=lambda row: (
                -_metric(row, selection) if select_descending else _metric(row, selection),
                -_metric(row, predictive) if predictive_descending else _metric(row, predictive),
                int(row["epoch"]),
            ),
        )[0]["epoch"]
    )
    return epoch, status


def select_stage_epoch(history: list[dict[str, Any]], checkpoint: dict[str, Any]) -> int:
    """Epoch-only form of :func:`select_stage_epoch_with_status`."""
    return select_stage_epoch_with_status(history, checkpoint)[0]
