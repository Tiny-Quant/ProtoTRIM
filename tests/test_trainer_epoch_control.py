"""Step 8A.5 — training control and short epoch integration.

Targets the real prototrim2.trainer and stages modules; no parallel training
implementation.  The short stage test mocks only the already-verified
single-batch computation (Step 8A.4) and validation evaluation so it can
isolate minibatch ordering, stage iteration, checkpoint selection and restore.

Run: uv run pytest tests/test_trainer_epoch_control.py -v
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from prototrim2.config import load_config
from prototrim2.model.core import ProtoTRIM2
from prototrim2.model.selection import GraphCandidate
from prototrim2.training.stages import load_stage_specs, select_stage_epoch_with_status
from prototrim2.training.trainer import (
    ProtoTRIM2Trainer,
    _set_step_lr,
    _stage_scheduler,
    _warmup_factor,
    stable_stage_seed,
)

ROOT = Path(__file__).resolve().parents[1]


def _config(dataset: str):
    return load_config(ROOT / "configs" / f"{dataset}.yaml")


@pytest.mark.parametrize("dataset", ("ba2motifs", "mutag", "spatial"))
def test_stage_seeds_are_stable_and_derived_from_archived_config(dataset):
    cfg = _config(dataset)
    seeds = []
    for stage in load_stage_specs(cfg):
        actual = stable_stage_seed(cfg.training.seed, stage.stage_id)
        digest = hashlib.sha256(f"{cfg.training.seed}:{stage.stage_id}".encode()).hexdigest()
        expected = int(digest[:16], 16) % (2**63 - 1)
        assert actual == expected
        assert actual == stable_stage_seed(cfg.training.seed, stage.stage_id)
        seeds.append(actual)
    assert len(seeds) == len(set(seeds)), "Different stages must have distinct RNG seeds"


def test_before_epoch_scheduler_uses_archived_boundary():
    cfg = _config("ba2motifs")
    ff = next(stage for stage in load_stage_specs(cfg) if stage.stage_id == "ff")
    scheduler = _stage_scheduler(ff, cfg.optimizer)
    assert scheduler == {"step_size": 50, "gamma": 0.5, "step_mode": "before_epoch"}

    p1 = torch.nn.Parameter(torch.tensor(1.0))
    p2 = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD(
        [{"params": [p1], "lr": 0.003}, {"params": [p2], "lr": 0.0015}]
    )
    starting = [0.003, 0.0015]
    for epoch, factor in ((1, 1.0), (49, 1.0), (50, 0.5), (99, 0.5), (100, 0.25)):
        _set_step_lr(optimizer, starting, scheduler["step_size"], scheduler["gamma"], epoch)
        for group, base in zip(optimizer.param_groups, starting):
            assert group["lr"] == pytest.approx(base * factor)


def test_spatial_stages_have_no_step_scheduler_and_default_warmup_is_off():
    cfg = _config("spatial")
    for stage in load_stage_specs(cfg):
        assert _stage_scheduler(stage, cfg.optimizer) is None
        assert _warmup_factor(cfg.optimizer, stage.stage_id, 1) == 1.0


def test_warmup_is_stage_specific_and_linear():
    base = _config("spatial").optimizer
    cfg = replace(base, warmup_epochs=4, warmup_stages=("joint",))
    for epoch, expected in ((1, 0.25), (2, 0.5), (3, 0.75), (4, 1.0), (5, 1.0)):
        assert _warmup_factor(cfg, "joint", epoch) == pytest.approx(expected)
        assert _warmup_factor(cfg, "ff", epoch) == 1.0


def test_checkpoint_selection_prefers_best_predictive_then_min_ce_then_earliest():
    cfg = _config("ba2motifs")
    ff = next(stage for stage in load_stage_specs(cfg) if stage.stage_id == "ff")
    assert ff.checkpoint["predictive_metric"] == "validation_balanced_accuracy"
    assert ff.checkpoint["selection_metric"] == "validation_ce"
    history = [
        {"epoch": 1, "validation_balanced_accuracy": 0.80, "validation_ce": 0.10},
        {"epoch": 2, "validation_balanced_accuracy": 0.90, "validation_ce": 0.55},
        {"epoch": 3, "validation_balanced_accuracy": 0.90, "validation_ce": 0.40},
        {"epoch": 4, "validation_balanced_accuracy": 0.90, "validation_ce": 0.40},
    ]
    assert select_stage_epoch_with_status(history, ff.checkpoint) == (3, "ok")
    # With a permissive predictive band, a slightly weaker epoch may win on CE.
    tolerant = dict(ff.checkpoint, predictive_tolerance=0.11)
    assert select_stage_epoch_with_status(history, tolerant) == (1, "ok")


def test_checkpoint_selection_handles_nonfinite_and_rejects_invalid_history():
    ff = next(s for s in load_stage_specs(_config("mutag")) if s.stage_id == "ff")
    good = {"epoch": 1, "validation_balanced_accuracy": 0.75, "validation_ce": 0.5}
    bad = {"epoch": 2, "validation_balanced_accuracy": math.nan, "validation_ce": 0.1}
    assert select_stage_epoch_with_status([good, bad], ff.checkpoint) == (
        1, "partial_nonfinite"
    )
    with pytest.raises(ValueError, match="missing metric"):
        select_stage_epoch_with_status([{"epoch": 1, "validation_ce": 0.4}], ff.checkpoint)
    with pytest.raises(ValueError, match="non-finite"):
        select_stage_epoch_with_status([bad], ff.checkpoint)
    with pytest.raises(ValueError, match="empty history"):
        select_stage_epoch_with_status([], ff.checkpoint)


def _tiny_candidates(cfg):
    """Provide enough eligible training parents for each BA-2Motifs slot."""
    k = cfg.model.prototypes.k_per_class
    edges = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]], dtype=torch.long
    )
    generator = torch.Generator().manual_seed(120)
    candidates = []
    for label in range(2):
        for j in range(k):
            ident = f"tiny_{label}_{j}"
            x = torch.randn((4, 10), generator=generator) * 0.1
            x[:, label] += 0.6
            data = Data(x=x, edge_index=edges.clone(), y=torch.tensor([label]))
            data.graph_id = ident
            candidates.append(GraphCandidate(graph_id=ident, label=label, data=data))
    return candidates


def test_short_real_stage_controls_minibatches_and_restores_best_checkpoint(monkeypatch):
    """Exercise the archived _run_stage loop while stubbing only model math/evaluation.

    Math is verified by 8A.3/8A.4. Here we check the loop itself: NumPy RNG,
    iterations/epoch, optimizer update count, history, and atomic restoration.
    """
    cfg = _config("ba2motifs")
    train_cfg = replace(
        cfg.training, device="cpu", batch_size=2, iterations_per_epoch=2
    )
    cfg = replace(cfg, training=train_cfg)
    ff = next(s for s in load_stage_specs(cfg) if s.stage_id == "ff")
    ff = replace(ff, epochs=3)

    torch.manual_seed(120)
    model = ProtoTRIM2(input_dim=10, edge_dim=None, num_classes=2, config=cfg.model)
    candidates = _tiny_candidates(cfg)
    model.initialize_prototypes(candidates, training_ids={c.graph_id for c in candidates})
    trainer = ProtoTRIM2Trainer(model, cfg)
    all_train_data = [c.data for c in candidates]
    observed_batches: list[tuple[str, ...]] = []

    def fake_train_batch(batch, optimizer, stage, epoch, *, collect_diagnostics=True):
        # Independent deterministic update to one genuine trainable model tensor.
        # The real forward/backward/Adam integration has already passed Step 8A.4.
        observed_batches.append(tuple(batch.graph_id))
        parameter = next(p for p in model.parameters() if p.requires_grad)
        optimizer.zero_grad()
        loss = 0.01 * parameter.reshape(-1)[0] + 0.001 * parameter.square().mean()
        loss.backward()
        optimizer.step()
        return loss.detach(), {}

    monkeypatch.setattr(trainer, "_train_batch", fake_train_batch)
    monkeypatch.setattr(
        "prototrim2.training.trainer.evaluate_four_state_panel",
        lambda model, examples, num_classes: {"status": "stubbed"},
    )
    scores = {1: (0.70, 0.50), 2: (0.90, 0.40), 3: (0.80, 0.30)}

    def fake_evaluate(validation_data, num_classes, stage, epoch):
        bacc, ce = scores[epoch]
        return {
            "validation_accuracy": bacc,
            "validation_balanced_accuracy": bacc,
            "validation_roc_auc": bacc,
            "validation_ce": ce,
        }

    monkeypatch.setattr(trainer, "_evaluate_active", fake_evaluate)
    monkeypatch.setattr(model, "maybe_refresh_prototypes", lambda stage_id, epoch: False)

    result = trainer._run_stage(
        ff, all_train_data, all_train_data, candidates,
        num_classes=2, seed=stable_stage_seed(cfg.training.seed, "ff"), progress=False,
    )
    assert len(result.history) == 3
    assert [row.epoch for row in result.history] == [1, 2, 3]
    assert result.best_epoch == 2
    assert result.checkpoint_selection_status == "ok"

    # Verify _run_stage used precisely the stage-local permutation stream.
    expected_rng = np.random.default_rng(stable_stage_seed(cfg.training.seed, "ff"))
    expected_batches = []
    for _ in range(3 * train_cfg.iterations_per_epoch):
        ix = expected_rng.permutation(len(candidates))[:train_cfg.batch_size]
        expected_batches.append(tuple(candidates[int(i)].graph_id for i in ix))
    assert observed_batches == expected_batches

    # Actual last-epoch state differs, but the trainer restores epoch 2.
    state2 = result.history[1].snapshot.state_dict
    state3 = result.history[2].snapshot.state_dict
    assert any(not torch.equal(state2[k], state3[k]) for k in state2)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor.cpu(), state2[name]), f"Not restored: {name}"
    assert model.get_bank_payload() == result.history[1].snapshot.bank
