"""Multi-stage trainer for ProtoTRIM2 Phase 2."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from tqdm.auto import tqdm

from .a0_diagnostics import A0MaskHealthAccumulator, A0TrainingStability
from .config import TRAINABLE_GROUPS, OptimizerConfig, ProtoTRIM2Config
from .diagnostics.finite_trace import FiniteTracer
from .evaluation import (
    evaluate_four_state_panel,
    mask_diagnostics,
    prediction_metrics,
    similarity_diagnostics,
)
from .losses import build_role_loss, evaluate_schedule
from .model import ProtoTRIM2
from .optim import StateSafeAdam, StateSafeRMSprop, StateSafeSGD
from .prototype_losses import (
    clustering_loss,
    diversity_loss,
    separation_loss,
    separation_within_margin_fraction,
)
from .selection import GraphCandidate
from .selection_geometry import tensor_state_hash
from .snapshot import TrainingSnapshot, capture_snapshot, restore_snapshot
from .stages import StageSpec, load_stage_specs, select_stage_epoch_with_status


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _gradient_clip(model: nn.Module, max_norm: float) -> dict[str, Any]:
    """Global L2 gradient-norm clip over every trainable parameter with a gradient.

    The norm is accumulated in float64 so that finite float32 gradients whose
    squares overflow float32 (observed up to ~7e20) are measured correctly. A
    non-finite gradient raises ``RuntimeError``: the optimizer step is never
    silently skipped. When the norm exceeds ``max_norm`` every gradient is scaled
    by the same factor ``max_norm / norm``, so the clipped global norm equals
    ``max_norm``. Gradients at or below the threshold are not touched.
    """
    named = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    group_sq: dict[str, float] = {}
    total_sq = 0.0
    for name, parameter in named:
        grad = parameter.grad.detach()
        if not bool(torch.isfinite(grad).all()):
            raise RuntimeError(f"non-finite gradient before clipping in parameter {name}")
        square = float(grad.to(torch.float64).square().sum())
        top = name.split(".", 1)[0]
        group_sq[top] = group_sq.get(top, 0.0) + square
        total_sq += square
    if not math.isfinite(total_sq):
        raise RuntimeError("gradient norm overflowed float64 accumulation")
    pre = math.sqrt(total_sq)
    clipped = pre > max_norm
    if clipped:
        scale = max_norm / pre
        with torch.no_grad():
            for _, parameter in named:
                parameter.grad.mul_(scale)
    dominant = max(group_sq, key=group_sq.get) if group_sq else None
    return {
        "pre_norm": pre,
        "post_norm": max_norm if clipped else pre,
        "clipped": clipped,
        "group_norm": {group: math.sqrt(value) for group, value in group_sq.items()},
        "dominant_group": dominant,
    }


def _clip_summary(records: list[dict[str, Any]], max_norm: float) -> dict[str, Any]:
    """Per-epoch clipping statistics written only when clipping is configured."""
    steps = len(records)
    if steps == 0:
        return {"grad_clip_max_norm": max_norm, "grad_clip_steps": 0}
    pre = sorted(item["pre_norm"] for item in records)
    groups: dict[str, float] = {}
    dominant: dict[str, int] = {}
    for item in records:
        for group, value in item["group_norm"].items():
            groups[group] = max(groups.get(group, 0.0), value)
        if item["dominant_group"] is not None:
            dominant[item["dominant_group"]] = dominant.get(item["dominant_group"], 0) + 1
    return {
        "grad_clip_max_norm": max_norm,
        "grad_clip_steps": steps,
        "grad_pre_clip_norm_max": pre[-1],
        "grad_pre_clip_norm_median": pre[steps // 2],
        "grad_post_clip_norm_max": max(item["post_norm"] for item in records),
        "grad_clip_fraction": sum(1 for item in records if item["clipped"]) / steps,
        "grad_clip_group_max_norm": groups,
        "grad_clip_dominant_group_counts": dominant,
    }


def _grad_norm(module: nn.Module | None) -> float:
    """L2 norm of a module's current gradients, or ``nan`` when it has none."""
    if module is None:
        return float("nan")
    total = 0.0
    seen = False
    for parameter in module.parameters():
        if parameter.grad is not None:
            total += float(parameter.grad.detach().pow(2).sum())
            seen = True
    return float(total**0.5) if seen else float("nan")


def stable_stage_seed(seed: int, stage_id: str) -> int:
    """Derive a process-independent stage seed."""
    digest = hashlib.sha256(f"{int(seed)}:{stage_id}".encode()).hexdigest()
    return int(digest[:16], 16) % (2**63 - 1)


def _set_step_lr(
    optimizer: torch.optim.Optimizer,
    initial_lrs: list[float],
    step_size: int,
    gamma: float,
    epoch: int,
) -> None:
    for group, base_lr in zip(optimizer.param_groups, initial_lrs, strict=True):
        group["lr"] = base_lr * (gamma ** (epoch // step_size))


def _configure_bn_mode(
    model: ProtoTRIM2,
    context_mode: Any,
    rationale_mode: Any,
) -> None:
    """Configure E_F/E_R BN state without overriding stage trainability."""
    for group, encoder, mode in (
        ("context_encoder", model.context_encoder, context_mode),
        ("rationale_encoder", model.rationale_encoder, rationale_mode),
    ):
        affine_train = bool(mode.affine_train)
        stats_train = bool(mode.stats_train)
        group_enabled = bool(
            model._active_stage and model._active_stage.trainable.get(group, False)
        )
        for module in encoder.modules():
            if not isinstance(module, nn.BatchNorm1d):
                continue
            module.train(stats_train)
            for parameter in (module.weight, module.bias):
                if parameter is not None:
                    parameter.requires_grad_(
                        bool(parameter.requires_grad and group_enabled and affine_train)
                    )


def _configure_trainability(model: ProtoTRIM2, stage: StageSpec) -> None:
    """Freeze everything, then selectively unfreeze stage-configured groups."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for group, enabled in stage.trainable.items():
        if enabled:
            for parameter in model.stage_parameters(group):
                parameter.requires_grad_(True)
    for group, encoder, trainability in (
        ("context_encoder", model.context_encoder, stage.context_encoder),
        ("rationale_encoder", model.rationale_encoder, stage.rationale_encoder),
    ):
        if stage.trainable.get(group, False):
            indices = trainability.layer_indices(len(encoder.blocks))
            for idx, block in enumerate(encoder.blocks):
                for parameter in block.parameters():
                    parameter.requires_grad_(idx in indices)
            structural_projection = getattr(encoder, "structural_projection", None)
            if structural_projection is not None:
                train_stem = trainability.mode == "all"
                for parameter in structural_projection.parameters():
                    parameter.requires_grad_(train_stem)


def _build_optimizer(
    model: ProtoTRIM2, stage: StageSpec, global_cfg: OptimizerConfig
) -> torch.optim.Optimizer:
    """Build Adam with one parameter group per six_step_v1 trainable group."""
    base_lr = stage.optimizer.get("learning_rate", global_cfg.learning_rate)
    base_wd = stage.optimizer.get("weight_decay", global_cfg.weight_decay)
    groups: list[dict[str, Any]] = []
    for name in TRAINABLE_GROUPS:
        selected = [p for p in model.stage_parameters(name) if p.requires_grad]
        if not selected:
            continue
        scale = float(stage.lr_scale.get(name, 1.0))
        if name == "context_encoder":
            scale *= float(stage.context_encoder.lr_scale)
        elif name == "rationale_encoder":
            scale *= float(stage.rationale_encoder.lr_scale)
        groups.append(
            {"params": selected, "lr": base_lr * scale, "weight_decay": base_wd, "name": name}
        )
    kind = global_cfg.type
    if kind in ("adam", "safe_adam"):
        if not groups:
            # No trainable parameters; return a dummy optimizer.
            return torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=base_lr)
        if kind == "adam":
            return torch.optim.Adam(groups)
        return StateSafeAdam(groups, lr=base_lr, weight_decay=base_wd)
    if kind == "safe_rmsprop":
        if not groups:
            return StateSafeRMSprop([torch.zeros(1, requires_grad=True)], lr=base_lr)
        return StateSafeRMSprop(
            groups, lr=base_lr, alpha=global_cfg.alpha if global_cfg.alpha is not None else 0.99,
            weight_decay=base_wd,
        )
    if kind == "safe_sgd":
        if not groups:
            return StateSafeSGD([torch.zeros(1, requires_grad=True)], lr=base_lr)
        return StateSafeSGD(
            groups, lr=base_lr,
            momentum=global_cfg.momentum if global_cfg.momentum is not None else 0.9,
            weight_decay=base_wd,
        )
    raise ValueError(f"unsupported optimizer type: {kind}")


def _warmup_factor(cfg: OptimizerConfig, stage_id: str, epoch: int) -> float:
    """Linear per-epoch ramp (epoch 1 -> 1/W ... epoch W -> 1) for configured stages."""
    if cfg.warmup_epochs <= 0 or stage_id not in cfg.warmup_stages:
        return 1.0
    return min(1.0, epoch / float(cfg.warmup_epochs))


def _parameter_count_message(model: ProtoTRIM2) -> str:
    """Summarize stage trainability using scalar parameter counts."""
    seen: set[int] = set()
    trainable_total = 0
    frozen_total = 0
    for parameter in model.parameters():
        identity = id(parameter)
        if identity in seen:
            continue
        seen.add(identity)
        if parameter.requires_grad:
            trainable_total += parameter.numel()
        else:
            frozen_total += parameter.numel()

    groups: list[str] = []
    for name in TRAINABLE_GROUPS:
        group_seen: set[int] = set()
        group_trainable = 0
        group_frozen = 0
        for parameter in model.stage_parameters(name):
            identity = id(parameter)
            if identity in group_seen:
                continue
            group_seen.add(identity)
            if parameter.requires_grad:
                group_trainable += parameter.numel()
            else:
                group_frozen += parameter.numel()
        groups.append(f"{name}={group_trainable}/{group_frozen}")
    return (
        f"parameters: trainable={trainable_total} frozen={frozen_total} numel; "
        "groups trainable/frozen=" + ", ".join(groups)
    )


def _progress_enabled(progress: bool | None) -> bool:
    return bool(sys.stderr.isatty()) if progress is None else bool(progress)


def _write_progress(message: str) -> None:
    tqdm.write(message, file=sys.stderr)


def _parent_refresh_message(
    stage_id: str,
    epoch: int,
    parents_before: tuple[str, ...],
    bank: Any,
) -> str:
    """Describe changed parent identities for one completed refresh event."""
    parents_after = tuple(bank.parent_ids) if bank is not None else ()
    changed = [
        (index, old, new)
        for index, (old, new) in enumerate(zip(parents_before, parents_after, strict=True))
        if old != new
    ]
    slots = bank.slots if bank is not None else ()
    details = (
        ", ".join(f"{slots[index].slot_id}: {old} -> {new}" for index, old, new in changed)
        or "none"
    )
    return (
        f"prototype-parent refresh: stage={stage_id} epoch={epoch}; "
        f"changed_slots={len(changed)} [{details}]"
    )


def _stage_scheduler(stage: StageSpec, global_cfg: OptimizerConfig) -> dict[str, Any] | None:
    """Return stage-local scheduler config or None."""
    scheduler = stage.optimizer.get("scheduler")
    if scheduler is None:
        return None
    return {
        "step_size": scheduler.get("step_size", 50),
        "gamma": scheduler.get("gamma", 0.5),
        "step_mode": scheduler.get("step_mode", "before_epoch"),
    }


@dataclass(frozen=True)
class EpochResult:
    """One evaluated epoch.

    ``snapshot`` is the ATOMIC (theta_t, P_t) pair; ``state``/``bank`` are
    thin views kept for artifact serialization only.  Checkpoint selection
    must restore the snapshot, never ``state`` alone (plan correction 3).
    """

    epoch: int
    train_loss: float
    metrics: dict[str, Any]
    ff_reference: dict[str, Any]
    snapshot: TrainingSnapshot

    @property
    def state(self) -> dict[str, Any]:
        return self.snapshot.state_dict

    @property
    def bank(self) -> dict[str, Any]:
        return self.snapshot.bank


@dataclass(frozen=True)
class StageResult:
    stage_id: str
    history: tuple[EpochResult, ...]
    entry_panel: dict[str, dict[str, Any]]
    best_panel: dict[str, dict[str, Any]]
    exit_panel: dict[str, dict[str, Any]]
    best_epoch: int
    checkpoint_selection_status: str = "ok"


@dataclass(frozen=True)
class TrainingResult:
    stages: tuple[StageResult, ...]
    final_state: dict[str, Any]
    final_bank: dict[str, Any]
    a0_validation_mask_health: tuple[dict[str, Any], ...] = ()
    a0_training_stability: dict[str, Any] | None = None


class ProtoTRIM2Trainer:
    """Multi-stage trainer for ProtoTRIM2 Phase 2."""

    def __init__(
        self,
        model: ProtoTRIM2,
        config: ProtoTRIM2Config,
    ) -> None:
        self.model = model
        self.config = config
        # Opt-in read-only finite tracing (diagnostic); None unless the env var is set.
        self._trace = FiniteTracer.from_env(model)
        self.optimizer_cfg = config.optimizer
        self._clip_records: list[dict[str, Any]] = []
        self.training_cfg = config.training
        self.device = _resolve_device(config.training.device)
        self.model.to(self.device)
        stages = getattr(config.training, "stages", None)
        if not stages:
            from .config import _default_single_stage

            config = _default_single_stage(config)
        self.stage_specs = load_stage_specs(config)
        self.a0_stability = A0TrainingStability() if config.run.a0_diagnostics else None
        self.a0_validation_mask_health: list[dict[str, Any]] = []

    def _attach_graph_ids(self, candidates: list[GraphCandidate]) -> list[Data]:
        """Return data list with graph_id attached for topology cache."""
        data_list: list[Data] = []
        for item in candidates:
            data = item.data
            data.graph_id = item.graph_id
            data_list.append(data)
        return data_list

    def _train_batch(
        self,
        batch: Batch,
        optimizer: torch.optim.Optimizer,
        stage: StageSpec,
        epoch: int,
        *,
        collect_diagnostics: bool = True,
    ) -> tuple[Tensor, dict[str, Any]]:
        """One optimization step of the Phase-1 objective.

            L = lam_CE*CE
              + lam_I*L_ret^I + lam_P*L_ret^P
              + lam_I^f*L_feat^I + lam_P^f*L_feat^P
              + lam_clst*L_clst + lam_sep*L_sep + lam_div*L_div

        Every term is independently enabled by its weight; an absent or
        ``none`` term is NOT computed at all (plan C16).
        """
        self.model.configure_stage(stage)
        optimizer.zero_grad()
        trace = self._trace
        if trace is not None:
            trace.set_context(epoch=epoch, stage=stage.stage_id,
                              graphs=int(batch.num_graphs), nodes=int(batch.num_nodes),
                              arcs=int(batch.edge_index.size(1)))
        detailed = self.model.forward_detailed(batch)
        prediction = detailed["prediction"]
        labels = batch.y.long()
        ce = F.cross_entropy(prediction.class_scores, labels)
        if trace is not None:
            trace.check_detailed(detailed)
            trace.check_loss(ce, {"ce": ce})
        loss = float(stage.objective.get("ce_weight", 1.0)) * ce

        diagnostics: dict[str, Any] = {"ce": float(ce.detach())} if collect_diagnostics else {}
        mask_outputs = detailed["mask_outputs"]

        # --- structural retention ------------------------------------------
        for role in ("instance", "prototype"):
            # The stage objective is the single source of loss configuration.
            retention_cfg = stage.objective.get(role)
            if retention_cfg is None or retention_cfg.type == "none":
                continue
            out = mask_outputs.get(role)
            if not out or not out.get("active"):
                continue
            loss_fn, loss_diag = build_role_loss(retention_cfg, epoch)
            pair_masks = out.get("pair_masks")
            probabilities = pair_masks["p"].flatten(0, 1) if pair_masks is not None else out["p"]
            valid_edges = (
                pair_masks["valid_e"].flatten(0, 1) if pair_masks is not None else out["valid_e"]
            )
            role_loss = loss_fn(probabilities, valid_edges)
            loss = loss + role_loss
            if collect_diagnostics:
                diagnostics[f"{role}_loss"] = float(role_loss.detach())
                diagnostics[f"{role}_loss_diag"] = loss_diag

        # --- target-conditioned feature expected-L0 -------------------------
        if self.model.feature_selection_enabled:
            feature_cfg = self.config.model.feature_selection
            feature_terms: dict[str, Tensor] = {}
            for role in ("instance", "prototype"):
                feature = (mask_outputs.get(role) or {}).get("feature")
                if feature is not None:
                    feature_terms[role] = feature.expected_l0.mean() / float(
                        feature.logits.size(-1)
                    )
            instance_term = feature_terms.get("instance", loss.new_zeros(()))
            prototype_term = feature_terms.get("prototype", loss.new_zeros(()))
            feature_loss = float(feature_cfg.regularization_weight) * (
                float(feature_cfg.instance_weight) * instance_term
                + float(feature_cfg.prototype_weight) * prototype_term
            )
            loss = loss + feature_loss
            if collect_diagnostics:
                diagnostics["feature_l0_loss"] = float(feature_loss.detach())
                diagnostics["instance_feature_retention"] = float(instance_term.detach())
                diagnostics["prototype_feature_retention"] = float(prototype_term.detach())

        # --- ProtGNN-style prototype terms ----------------------------------
        terms = stage.objective.get("prototype_terms")
        if terms is not None:
            loss, term_diagnostics = self._add_prototype_terms(
                loss,
                terms,
                detailed,
                labels,
                epoch,
                collect_diagnostics=collect_diagnostics,
            )
            diagnostics.update(term_diagnostics)

        loss.backward()
        if trace is not None:
            trace.check_loss(loss, {})
            groups = trace.check_gradients()
            trace.record_step({"loss": float(loss.detach()), "ce": float(ce.detach()),
                               "grad_groups": groups})
        if self.optimizer_cfg.grad_clip_norm is not None:
            self._clip_records.append(
                _gradient_clip(self.model, float(self.optimizer_cfg.grad_clip_norm))
            )
        if self.a0_stability is not None:
            self.a0_stability.observe_before_step(
                loss=loss,
                model=self.model,
                mask_outputs=mask_outputs,
                labels=labels,
            )
        optimizer.step()
        if trace is not None:
            trace.check_parameters(optimizer, "post_step")
        if self.a0_stability is not None:
            self.a0_stability.observe_after_step(optimizer)
        return loss, diagnostics

    def _add_prototype_terms(
        self,
        loss: Tensor,
        terms: Any,
        detailed: dict[str, Any],
        labels: Tensor,
        epoch: int,
        *,
        collect_diagnostics: bool = True,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Clustering / separation / diversity (plan C15).

        Clustering and separation consume the ACTIVE similarity distance --
        literally the same tensor the prediction score was derived from --
        unless the explicit recorded ``pooled_embedding`` escape hatch is set.
        """
        diagnostics: dict[str, Any] = {}

        distance = detailed["similarity"].distance
        if collect_diagnostics:
            diagnostics["prototype_distance_source"] = terms.distance_source

        clustering = terms.clustering
        if clustering is not None and clustering.weight is not None:
            weight = evaluate_schedule(clustering.weight, epoch)
            if weight != 0.0:
                value = weight * clustering_loss(distance, labels)
                loss = loss + value
                if collect_diagnostics:
                    diagnostics["clustering_loss"] = float(value.detach())
                    diagnostics["clustering_weight"] = weight

        separation = terms.separation
        if separation is not None and separation.weight is not None:
            weight = evaluate_schedule(separation.weight, epoch)
            if weight != 0.0:
                margin = float(separation.margin)
                value = weight * separation_loss(distance, labels, margin)
                loss = loss + value
                if collect_diagnostics:
                    diagnostics["separation_loss"] = float(value.detach())
                    diagnostics["separation_weight"] = weight
                    diagnostics["separation_margin"] = margin
                    diagnostics["separation_within_margin_fraction"] = (
                        separation_within_margin_fraction(distance, labels, margin)
                    )

        diversity = terms.diversity
        if diversity is not None and diversity.weight is not None:
            weight = evaluate_schedule(diversity.weight, epoch)
            if weight != 0.0 and self.model.bank is not None:
                slot_classes = torch.tensor(
                    self.model.bank.slot_classes,
                    dtype=torch.long,
                    device=detailed["prototype_encoding"].node_embeddings.device,
                )
                from .similarity.embedding import task_readout

                prototype_readouts = task_readout(detailed["prototype_view"], self.model.task)
                diversity_value = diversity_loss(prototype_readouts, slot_classes, diversity.s_max)
                value = weight * diversity_value
                loss = loss + value
                if collect_diagnostics:
                    diagnostics["diversity_loss"] = float(value.detach())
                    diagnostics["diversity_weight"] = weight
        return loss, diagnostics

    def _evaluate_active(
        self,
        validation_data: list[Data],
        num_classes: int,
        stage: StageSpec,
        epoch: int,
    ) -> dict[str, Any]:
        self.model.eval()
        with torch.no_grad():
            batch = self.model._batchify_eval(validation_data).to(self.device)
            detailed = self.model.forward_detailed(batch, deterministic=True)
            metrics = prediction_metrics(
                detailed["prediction"].probabilities, batch.y.long(), num_classes
            )
            diagnostics = mask_diagnostics(detailed["mask_outputs"])
            diagnostics.update(similarity_diagnostics(detailed.get("similarity")))
            if self.a0_stability is not None:
                health = A0MaskHealthAccumulator(
                    stage=stage.stage_id,
                    epoch=epoch,
                    partition="validation",
                )
                health.observe(
                    detailed["mask_outputs"],
                    batch.y,
                    self.model.bank.slots,
                    instance_ids=list(batch.graph_id),
                )
                a0_health = health.to_payload()
                self.a0_validation_mask_health.append(a0_health)
                diagnostics["a0_mask_health"] = a0_health
        prefixed_diagnostics = {f"validation_{k}": v for k, v in diagnostics.items()}
        result = {f"validation_{k}": v for k, v in metrics.items()} | prefixed_diagnostics
        # Add retention_max for MM-style sparse selection.
        rho_i = prefixed_diagnostics.get("validation_instance_rho_p", float("nan"))
        rho_p = prefixed_diagnostics.get("validation_prototype_rho_p", float("nan"))
        values = [v for v in (rho_i, rho_p) if v == v]
        result["validation_retention_max"] = max(values) if values else float("nan")
        return result

    def _evaluate_ff_reference(
        self,
        validation_data: list[Data],
        num_classes: int,
    ) -> dict[str, Any]:
        self.model.eval()
        with torch.no_grad():
            batch = self.model._batchify_eval(validation_data).to(self.device)
            detailed = self.model.forward_detailed(
                batch, state=("full", "full"), deterministic=True
            )
            metrics = prediction_metrics(
                detailed["prediction"].probabilities, batch.y.long(), num_classes
            )
        return {f"ff_{k}": v for k, v in metrics.items()}

    def _snapshot(self, stage_id: str | None = None, epoch: int | None = None) -> TrainingSnapshot:
        """Capture the atomic (neural state, prototype bank) pair."""
        return capture_snapshot(self.model, stage_id=stage_id, epoch=epoch)

    def _restore(self, snapshot: TrainingSnapshot) -> None:
        """Restore parameters AND prototype bank AND selector event state."""
        restore_snapshot(self.model, snapshot)

    def _run_stage(
        self,
        stage: StageSpec,
        train_data: list[Data],
        validation_data: list[Data],
        train_examples: list[GraphCandidate],
        num_classes: int,
        seed: int,
        progress: bool | None,
    ) -> StageResult:
        show_progress = _progress_enabled(progress)
        if show_progress:
            _write_progress(f"stage start: {stage.stage_id} ({stage.epochs} epochs)")
        self.model.configure_stage(stage)
        _configure_trainability(self.model, stage)
        _configure_bn_mode(self.model, stage.context_batch_norm, stage.rationale_batch_norm)
        cache_frozen_graph_context = not stage.context_batch_norm.stats_train and not any(
            parameter.requires_grad for parameter in self.model.context_encoder.parameters()
        )
        self.model.set_frozen_context_cache(cache_frozen_graph_context)
        if show_progress:
            _write_progress(f"stage {stage.stage_id} {_parameter_count_message(self.model)}")
        optimizer = _build_optimizer(self.model, stage, self.optimizer_cfg)
        scheduler = _stage_scheduler(stage, self.optimizer_cfg)
        initial_lrs = [float(g["lr"]) for g in optimizer.param_groups]

        batch_rng = np.random.default_rng(seed)
        batch_size = self.training_cfg.batch_size
        iterations = self.training_cfg.iterations_per_epoch

        # Entry panel (validation-only developmental panel).
        self.model.eval()
        entry_panel = evaluate_four_state_panel(self.model, validation_data, num_classes)

        history: list[EpochResult] = []
        states: dict[int, TrainingSnapshot] = {}
        best_epoch = stage.epochs

        bar = tqdm(
            total=stage.epochs,
            desc=f"train {stage.stage_id}",
            unit="epoch",
            disable=not show_progress,
            leave=True,
        )
        try:
            for epoch in range(1, stage.epochs + 1):
                epoch_started = time.perf_counter()
                if scheduler is not None:
                    _set_step_lr(
                        optimizer, initial_lrs, scheduler["step_size"], scheduler["gamma"], epoch
                    )
                elif self.optimizer_cfg.warmup_epochs > 0:
                    # Reset to the stage rate each epoch so warmup never compounds.
                    for group, initial in zip(optimizer.param_groups, initial_lrs, strict=True):
                        group["lr"] = initial
                warm = _warmup_factor(self.optimizer_cfg, stage.stage_id, epoch)
                if warm != 1.0:
                    for group in optimizer.param_groups:
                        group["lr"] = float(group["lr"]) * warm

                self.model.train()
                _configure_bn_mode(
                    self.model, stage.context_batch_norm, stage.rationale_batch_norm
                )
                updates_at_epoch_start = int(getattr(optimizer, "updates_applied", 0))
                epoch_loss = torch.zeros((), dtype=torch.float64, device=self.device)
                self._clip_records = []
                processed = 0
                loss_components: dict[str, float] = {}
                active_loss_configuration: dict[str, Any] = {}

                for _ in range(iterations):
                    indices = batch_rng.permutation(len(train_data))[:batch_size]
                    selected = [train_data[int(i)] for i in indices]
                    batch = Batch.from_data_list(selected).to(self.device)

                    loss, batch_diagnostics = self._train_batch(
                        batch,
                        optimizer,
                        stage,
                        epoch,
                        collect_diagnostics=self.a0_stability is not None,
                    )
                    if self.a0_stability is not None:
                        for key, value in batch_diagnostics.items():
                            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                                loss_components[key] = loss_components.get(key, 0.0) + float(value)
                        for key, value in batch_diagnostics.items():
                            if key.endswith("_loss_diag"):
                                active_loss_configuration[key] = value

                    count = int(batch.num_graphs)
                    epoch_loss += loss.detach().to(torch.float64) * count
                    processed += count
                training_seconds = time.perf_counter() - epoch_started
                if isinstance(optimizer, (StateSafeAdam, StateSafeRMSprop, StateSafeSGD)):
                    applied = optimizer.updates_applied - updates_at_epoch_start
                    if applied != iterations:
                        raise RuntimeError(
                            f"optimizer applied {applied} updates for {iterations} steps "
                            f"in {stage.stage_id} epoch {epoch} (silent skip)"
                        )
                    optimizer_health = optimizer.health()
                else:
                    optimizer_health = None

                # Masker gradient norms from the LAST optimization step of
                # this epoch, captured before zero_grad of the next step.  A
                # converged healthy masker may legitimately have small
                # gradients, so this is a trajectory diagnostic only and is
                # never a gate.
                masker_grad = {
                    f"{role}_masker_grad_norm": _grad_norm(module)
                    for role, module in (
                        ("instance", self.model.instance_masker),
                        ("prototype", self.model.prototype_masker),
                    )
                }

                # Refresh prototypes after training updates.
                if self.model.bank is not None:
                    parents_before = tuple(self.model.bank.parent_ids)
                else:
                    parents_before = ()
                refreshed = self.model.maybe_refresh_prototypes(stage.stage_id, epoch)
                if refreshed and show_progress:
                    _write_progress(
                        _parent_refresh_message(
                            stage.stage_id, epoch, parents_before, self.model.bank
                        )
                    )

                # Evaluate on validation data only.
                validation_started = time.perf_counter()
                active_metrics = self._evaluate_active(validation_data, num_classes, stage, epoch)
                if stage.state == ("full", "full"):
                    ff_metrics = {
                        f"ff_{metric}": active_metrics[f"validation_{metric}"]
                        for metric in ("accuracy", "balanced_accuracy", "roc_auc", "ce")
                    }
                else:
                    ff_metrics = self._evaluate_ff_reference(validation_data, num_classes)
                validation_seconds = time.perf_counter() - validation_started

                snapshot = self._snapshot(stage_id=stage.stage_id, epoch=epoch)
                states[epoch] = snapshot

                metrics = {
                    "epoch": epoch,
                    "train_loss": float(epoch_loss.div(max(processed, 1)).cpu()),
                    "training_seconds": training_seconds,
                    "validation_seconds": validation_seconds,
                    "epoch_seconds": time.perf_counter() - epoch_started,
                    **active_metrics,
                    **ff_metrics,
                    **masker_grad,
                }
                if optimizer_health is not None:
                    metrics["optimizer_health"] = optimizer_health
                    metrics["optimizer_lr"] = [float(g["lr"]) for g in optimizer.param_groups]
                if self.optimizer_cfg.grad_clip_norm is not None:
                    metrics.update(
                        _clip_summary(self._clip_records, float(self.optimizer_cfg.grad_clip_norm))
                    )
                if self.a0_stability is not None:
                    metrics["training_loss_components"] = {
                        key: value / max(iterations, 1) for key, value in loss_components.items()
                    }
                    metrics["active_loss_configuration"] = dict(active_loss_configuration)
                history.append(
                    EpochResult(
                        epoch=epoch,
                        train_loss=metrics["train_loss"],
                        metrics=metrics,
                        ff_reference=ff_metrics,
                        snapshot=snapshot,
                    )
                )
                postfix = {"loss": metrics["train_loss"]}
                for key, short in (
                    ("validation_accuracy", "val_acc"),
                    ("validation_balanced_accuracy", "val_bacc"),
                    ("validation_instance_rho_p", "rho_i"),
                    ("validation_prototype_rho_p", "rho_p"),
                ):
                    value = metrics.get(key)
                    if value is not None and np.isfinite(value):
                        postfix[short] = float(value)
                bar.set_postfix(postfix, refresh=False)
                bar.update(1)
        finally:
            bar.close()

        # Select and restore the best checkpoint.  A missing metric name or an
        # all-non-finite history is a hard error: silently falling back to the
        # last epoch would hide a configuration error behind a plausible run.
        best_epoch, selection_status = select_stage_epoch_with_status(
            [result.metrics for result in history], stage.checkpoint
        )
        if show_progress:
            _write_progress(
                f"selected best epoch: stage={stage.stage_id} epoch={best_epoch} "
                f"checkpoint={stage.checkpoint['selection_metric']}"
            )
        # Exit panel: the final epoch's state, before restoring the best one.
        self.model.eval()
        exit_panel = evaluate_four_state_panel(self.model, validation_data, num_classes)

        # Best panel: restore the atomic (theta, P) pair of the selected epoch.
        self._restore(history[best_epoch - 1].snapshot)
        self.model.eval()
        best_panel = evaluate_four_state_panel(self.model, validation_data, num_classes)

        if show_progress:
            _write_progress(f"stage end: {stage.stage_id} (selected epoch {best_epoch})")

        return StageResult(
            stage_id=stage.stage_id,
            history=tuple(history),
            entry_panel=entry_panel,
            best_panel=best_panel,
            exit_panel=exit_panel,
            best_epoch=best_epoch,
            checkpoint_selection_status=selection_status,
        )

    def train(
        self,
        train_data: list[Data],
        validation_data: list[Data],
        train_examples: list[GraphCandidate],
        num_classes: int,
        *,
        progress: bool | None = None,
    ) -> TrainingResult:
        stage_results: list[StageResult] = []
        for stage_spec in self.stage_specs:
            if stage_results:
                previous = stage_results[-1]
                if self.model.selector.should_refresh_after_best(previous.stage_id):
                    self._refresh_after_best_stage(previous)
            result = self._run_stage(
                stage_spec,
                train_data,
                validation_data,
                train_examples,
                num_classes,
                seed=stable_stage_seed(self.training_cfg.seed, stage_spec.stage_id),
                progress=progress,
            )
            stage_results.append(result)

        final = self._snapshot()
        self.model.set_frozen_context_cache(False)
        return TrainingResult(
            stages=tuple(stage_results),
            final_state=final.state_dict,
            final_bank=final.bank,
            a0_validation_mask_health=tuple(self.a0_validation_mask_health),
            a0_training_stability=(
                None if self.a0_stability is None else self.a0_stability.to_payload()
            ),
        )

    def _refresh_after_best_stage(self, stage_result: StageResult) -> None:
        """Refresh real parents from the restored best E_F before next-stage init."""
        if self.model.bank is None:
            raise RuntimeError("cannot refresh prototype parents before bank initialization")
        checkpoint = self._snapshot(stage_result.stage_id, stage_result.best_epoch)
        before = list(self.model.bank.parent_ids)
        checkpoint_hash = _snapshot_sha256(checkpoint)
        context_hash = tensor_state_hash(self.model.context_encoder)
        if not self.model.refresh_prototypes_after_best_stage(
            stage_result.stage_id, stage_result.best_epoch
        ):
            raise RuntimeError(
                f"selector declared refresh_after_best for {stage_result.stage_id!r} "
                "but the model did not refresh"
            )
        self.model.architecture_events.append(
            {
                "event": "prototype_parents_refreshed_after_best_checkpoint",
                "source_stage": stage_result.stage_id,
                "source_epoch": int(stage_result.best_epoch),
                "restored_checkpoint_sha256": checkpoint_hash,
                "context_encoder_state_sha256": context_hash,
                "pre_refresh_parent_ids": before,
                "post_refresh_parent_ids": list(self.model.bank.parent_ids),
                "distance_cache_identity": dict(self.model._selection_geometry_metadata),
            }
        )


def _snapshot_sha256(snapshot: TrainingSnapshot) -> str:
    """Hash the complete restored neural/bank snapshot deterministically."""
    digest = hashlib.sha256()
    for name, tensor in sorted(snapshot.state_dict.items()):
        value = tensor.detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    digest.update(json.dumps(snapshot.bank, sort_keys=True, default=str).encode("utf-8"))
    return digest.hexdigest()
