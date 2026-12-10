"""Step 8A.4 — real ProtoTRIM2 forward/backward/optimizer integration.

Uses synthetic, class-labelled graphs with the exact archived model/stage/optimizer
configurations. No archived checkpoint is loaded: this tests a *new* single
training step, not historical run parity (that comes in Step 8B).

Run: uv run pytest tests/test_trainer_single_batch.py -v
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch, Data

from prototrim2.config import load_config
from prototrim2.model.core import ProtoTRIM2
from prototrim2.training.optim import StateSafeAdam
from prototrim2.model.selection import GraphCandidate
from prototrim2.training.stages import load_stage_specs
from prototrim2.training.trainer import (
    ProtoTRIM2Trainer,
    _build_optimizer,
    _configure_bn_mode,
    _configure_trainability,
)

ROOT = Path(__file__).resolve().parents[1]

# (dataset, stage, number of raw features, classes): exercise both graph
# classification and rooted spatial node classification with feature selection.
CASES = [
    ("ba2motifs", "ff", 10, 2),
    ("ba2motifs", "mf", 10, 2),
    ("mutag", "mm", 7, 2),
    ("spatial", "joint", 256, 3),
]


def _synthetic_candidates(num_classes: int, k: int, input_dim: int, *, rooted: bool):
    """Small, real PyG graphs; exactly k eligible parents per class."""
    generator = torch.Generator().manual_seed(3041)
    # A 6-cycle with two chords, represented by both directed arcs.
    undirected = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)]
    arcs = [(u, v) for u, v in undirected] + [(v, u) for u, v in undirected]
    edge_index = torch.tensor(arcs, dtype=torch.long).T.contiguous()
    candidates = []
    for cls in range(num_classes):
        for index in range(k):
            graph_id = f"training_c{cls}_g{index}"
            x = 0.25 * torch.randn((6, input_dim), generator=generator)
            # Non-identical examples, with class signal, to avoid trivial ties.
            x[:, cls % input_dim] += 0.7 + 0.1 * index
            data = Data(
                x=x,
                edge_index=edge_index.clone(),
                y=torch.tensor([cls], dtype=torch.long),
                graph_id=graph_id,
            )
            if rooted:
                data.target_node_index = torch.tensor([2], dtype=torch.long)
            candidates.append(GraphCandidate(graph_id=graph_id, label=cls, data=data))
    return candidates


def _first_adam_step(before: torch.Tensor, grad: torch.Tensor, group: dict):
    """Independent t=1 Adam reference with coupled L2 decay, in float64."""
    beta1, beta2 = group["betas"]
    theta = before.to(torch.float64)
    effective_grad = grad.to(torch.float64) + group["weight_decay"] * theta
    m1 = (1.0 - beta1) * effective_grad
    v1 = (1.0 - beta2) * effective_grad.square()
    corrected_m = m1 / (1.0 - beta1)
    corrected_v = v1 / (1.0 - beta2)
    expected = theta - group["lr"] * corrected_m / (corrected_v.sqrt() + group["eps"])
    return expected.to(before.dtype)


@pytest.mark.parametrize("dataset,stage_id,input_dim,num_classes", CASES)
def test_real_single_batch_update_matches_adam_and_freezing(
    dataset, stage_id, input_dim, num_classes
):
    torch.manual_seed(2048)
    cfg = load_config(ROOT / "configs" / f"{dataset}.yaml")
    stage = next(s for s in load_stage_specs(cfg) if s.stage_id == stage_id)
    assert cfg.optimizer.type == "safe_adam", "This test expects archived StateSafeAdam"

    model = ProtoTRIM2(
        input_dim=input_dim,
        edge_dim=None,
        num_classes=num_classes,
        config=cfg.model,
    )
    candidates = _synthetic_candidates(
        num_classes, cfg.model.prototypes.k_per_class, input_dim,
        rooted=(cfg.model.task == "node_classification"),
    )
    model.initialize_prototypes(
        candidates, training_ids={candidate.graph_id for candidate in candidates}
    )
    original_parent_ids = tuple(model.bank.parent_ids)
    trainer = ProtoTRIM2Trainer(model, cfg)

    # Exact setup in ProtoTRIM2Trainer._run_stage, including the one-time
    # context->rationale initialization *before* snapshotting parameters.
    model.configure_stage(stage)
    _configure_trainability(model, stage)
    model.train()
    _configure_bn_mode(model, stage.context_batch_norm, stage.rationale_batch_norm)
    optimizer = _build_optimizer(model, stage, trainer.optimizer_cfg)
    assert isinstance(optimizer, StateSafeAdam)

    expected_groups = {
        name for name, enabled in stage.trainable.items()
        if enabled and model.stage_parameters(name)
    }
    assert {group["name"] for group in optimizer.param_groups} == expected_groups
    assert all(
        param.requires_grad
        for group in optimizer.param_groups for param in group["params"]
    )

    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    by_id = {id(param): (name, param) for name, param in model.named_parameters()}
    chosen = [candidates[0].data, candidates[len(candidates) // num_classes].data]
    if num_classes == 3:
        chosen.append(candidates[2 * (len(candidates) // num_classes)].data)
    batch = Batch.from_data_list(chosen).to(trainer.device)

    loss, diagnostics = trainer._train_batch(
        batch, optimizer, stage, epoch=1, collect_diagnostics=True
    )
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert math.isfinite(diagnostics["ce"])
    assert optimizer.updates_applied == 1
    assert tuple(model.bank.parent_ids) == original_parent_ids

    changed_groups = set()
    for group in optimizer.param_groups:
        group_name = group["name"]
        for parameter in group["params"]:
            name, _ = by_id[id(parameter)]
            grad = parameter.grad
            if grad is None:
                # Some enabled parameters can be unused for a particular batch.
                assert torch.equal(parameter.detach(), before[name])
                continue
            assert bool(torch.isfinite(grad).all()), f"nonfinite gradient: {name}"
            expected = _first_adam_step(before[name], grad, group)
            torch.testing.assert_close(
                parameter.detach(), expected, rtol=1e-6, atol=2e-7,
                msg=f"incorrect first optimizer update: {name}",
            )
            state = optimizer.state[parameter]
            assert state["step"] == 1
            assert state["exp_avg"].dtype == torch.float64
            assert state["exp_avg_sq"].dtype == torch.float64
            if not torch.equal(parameter.detach(), before[name]):
                changed_groups.add(group_name)

    # Frozen parameters must be bitwise unchanged, even if used in forward.
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert parameter.grad is None, f"frozen parameter has gradient: {name}"
            assert torch.equal(parameter.detach(), before[name]), (
                f"frozen parameter changed: {name}"
            )

    # Every stage-enabled module must actually participate in optimization.
    assert changed_groups == expected_groups, (
        f"Expected updates in {expected_groups}, observed {changed_groups}"
    )
