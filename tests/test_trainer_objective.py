"""Step 8A.3: frozen-run training objective parity (no dataset or checkpoint needed).

Run: uv run pytest tests/test_trainer_objective.py -v

Calls the real ProtoTRIM2Trainer._train_batch with a tiny differentiable
forward fixture and a zero-LR optimizer. Expected losses and gradients are
constructed independently from the mathematical definitions. Optimizer update
parity and the real-model forward/backward path belong to Step 8A.4.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from prototrim2.config import load_config
from prototrim2.training.stages import load_stage_specs
from prototrim2.training.trainer import ProtoTRIM2Trainer

ROOT = Path(__file__).resolve().parents[1]
DTYPE = torch.float64

# Freeze the expected weights independently of the loaded configurations.
# (instance-edge, prototype-edge, instance-gene, prototype-gene)
EXPECTED = {
    "ba2motifs": {"ff": (0, 0, 0, 0), "mf": (.1, 0, 0, 0), "mm": (.2, .2, 0, 0)},
    "mutag": {"ff": (0, 0, 0, 0), "mf": (.1, 0, 0, 0), "mm": (.2, .2, 0, 0)},
    "spatial": {"ff": (0, 0, 0, 0), "joint": (.2, .2, .05, .05)},
}


def _role_mass(p: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Expected retained fraction: average per graph/pair, then across graphs/pairs."""
    assert p.shape == valid.shape
    p = p.reshape(-1, p.shape[-1])
    valid = valid.reshape(-1, valid.shape[-1])
    per_graph_or_pair = (p * valid).sum(-1) / valid.sum(-1).clamp(min=1)
    return per_graph_or_pair.mean()


class _FixedForwardModel(nn.Module):
    """Small differentiable fixture; only the trainer's objective is under test."""

    def __init__(self, *, feature_selection_enabled: bool, num_classes: int):
        super().__init__()
        self.feature_selection_enabled = feature_selection_enabled
        logits = [[1.2, -0.3], [-0.5, 1.1]] if num_classes == 2 else [
            [1.2, -0.3, 0.2], [-0.5, 1.1, -0.1]
        ]
        self.class_scores = nn.Parameter(torch.tensor(logits, dtype=DTYPE))
        self.instance_logits = nn.Parameter(torch.tensor([
            [-0.2, 0.4, -1.0], [0.5, -0.8, 0.7]
        ], dtype=DTYPE))
        self.prototype_logits = nn.Parameter(torch.tensor([
            [[-0.5, 0.7, 0.3], [0.9, -0.1, -0.4]],
            [[0.2, 0.8, -0.9], [-0.6, 0.5, 0.1]],
        ], dtype=DTYPE))
        self.instance_feature_logits = nn.Parameter(torch.tensor([
            [1.2, -0.5, 0.3, -1.0], [-0.1, 0.5, -0.7, 1.0]
        ], dtype=DTYPE))
        self.prototype_feature_logits = nn.Parameter(torch.tensor([
            [0.4, -0.2, 0.8, -0.9], [-0.8, 0.3, 0.6, -0.1]
        ], dtype=DTYPE))
        self.instance_valid = torch.tensor([
            [1, 0, 1], [1, 1, 0]
        ], dtype=DTYPE)
        # [B, K, U] tests the real trainer's flatten(0, 1) path.
        self.prototype_valid = torch.tensor([
            [[1, 1, 0], [1, 0, 1]],
            [[0, 1, 1], [1, 1, 0]],
        ], dtype=DTYPE)
        self.active_stage = None

    def configure_stage(self, stage):
        self.active_stage = stage

    @staticmethod
    def _feature(logits):
        return SimpleNamespace(logits=logits, expected_l0=torch.sigmoid(logits).sum(-1))

    def forward_detailed(self, batch):
        stage = self.active_stage
        i_active = stage.instance_mask != "full"
        p_active = stage.prototype_mask != "full"
        instance = {
            "active": i_active,
            "p": self.instance_logits.sigmoid(),
            "valid_e": self.instance_valid,
        }
        prototype = {
            "active": p_active,
            "pair_masks": {
                "p": self.prototype_logits.sigmoid(),
                "valid_e": self.prototype_valid,
            },
        }
        if self.feature_selection_enabled and i_active:
            instance["feature"] = self._feature(self.instance_feature_logits)
        if self.feature_selection_enabled and p_active:
            prototype["feature"] = self._feature(self.prototype_feature_logits)
        return {
            "prediction": SimpleNamespace(class_scores=self.class_scores),
            "mask_outputs": {"instance": instance, "prototype": prototype},
        }


def _expected_objective(model, weights, labels):
    w_i, w_p, w_fi, w_fp = weights
    expected = F.cross_entropy(model.class_scores, labels)
    if w_i:
        expected = expected + w_i * _role_mass(
            model.instance_logits.sigmoid(), model.instance_valid
        )
    if w_p:
        expected = expected + w_p * _role_mass(
            model.prototype_logits.sigmoid(), model.prototype_valid
        )
    if w_fi:
        expected = expected + w_fi * model.instance_feature_logits.sigmoid().mean()
    if w_fp:
        expected = expected + w_fp * model.prototype_feature_logits.sigmoid().mean()
    return expected


def _check_config_weights(cfg, stage, weights):
    wi, wp, wfi, wfp = weights
    assert stage.objective["ce_weight"] == 1.0
    assert stage.objective["prototype_terms"] is None
    for role, wanted in (("instance", wi), ("prototype", wp)):
        retention = stage.objective[role]
        if wanted == 0:
            assert retention is None or retention.type == "none"
        else:
            assert retention is not None and retention.type == "probability_mass"
            assert retention.weight.type == "constant"
            assert retention.weight.value == pytest.approx(wanted)
    feature = cfg.model.feature_selection
    if wfi == wfp == 0:
        # The Spatial FF stage has the feature selector configured globally,
        # but both rationales are full, so no feature term is applied.
        assert not feature.enabled or stage.state == ("full", "full")
    else:
        assert feature.enabled
        assert feature.regularization_weight * feature.instance_weight == pytest.approx(wfi)
        assert feature.regularization_weight * feature.prototype_weight == pytest.approx(wfp)
        assert stage.state == ("learned", "learned")


def _trainer_with_fixed_forward(model, cfg):
    # Bypass real dataset/model setup while exercising the real trainer method.
    trainer = object.__new__(ProtoTRIM2Trainer)
    trainer.model = model
    trainer.config = cfg
    trainer._trace = None
    trainer.a0_stability = None
    trainer.optimizer_cfg = SimpleNamespace(grad_clip_norm=None)
    return trainer


@pytest.mark.parametrize(
    "dataset,stage_id",
    [(dataset, stage) for dataset, stages in EXPECTED.items() for stage in stages],
)
def test_archived_objective_matches_independent_loss_and_gradients(dataset, stage_id):
    cfg = load_config(ROOT / "configs" / f"{dataset}.yaml")
    stage = next(s for s in load_stage_specs(cfg) if s.stage_id == stage_id)
    weights = EXPECTED[dataset][stage_id]
    _check_config_weights(cfg, stage, weights)
    model = _FixedForwardModel(
        feature_selection_enabled=cfg.model.feature_selection.enabled,
        num_classes=3 if dataset == "spatial" else 2,
    )
    batch = SimpleNamespace(y=torch.tensor([0, 1], dtype=torch.long))
    params = list(model.parameters())

    independent_loss = _expected_objective(model, weights, batch.y)
    independent_grads = torch.autograd.grad(
        independent_loss, params, allow_unused=True
    )

    # A no-op optimizer lets us test the actual _train_batch loss and backward
    # without conflating objective correctness with optimizer updates (8A.4).
    optimizer = torch.optim.SGD(params, lr=0.0)
    trainer = _trainer_with_fixed_forward(model, cfg)
    actual_loss, info = trainer._train_batch(
        batch, optimizer, stage, epoch=1, collect_diagnostics=True
    )
    torch.testing.assert_close(actual_loss.detach(), independent_loss.detach(), rtol=0, atol=1e-12)
    torch.testing.assert_close(
        torch.tensor(info["ce"], dtype=DTYPE),
        F.cross_entropy(model.class_scores, batch.y).detach(),
        rtol=0, atol=1e-12,
    )

    for parameter, wanted_grad in zip(params, independent_grads, strict=True):
        if wanted_grad is None:
            assert parameter.grad is None
        else:
            assert parameter.grad is not None
            torch.testing.assert_close(parameter.grad, wanted_grad, rtol=0, atol=1e-12)

    assert ("instance_loss" in info) == (weights[0] > 0)
    assert ("prototype_loss" in info) == (weights[1] > 0)
    # When enabled globally, the trainer records a zero feature loss even
    # for FF, where no role has an active feature rationale.
    assert ("feature_l0_loss" in info) == cfg.model.feature_selection.enabled
    if "feature_l0_loss" in info:
        expected_feature = (
            weights[2] * model.instance_feature_logits.sigmoid().mean()
            + weights[3] * model.prototype_feature_logits.sigmoid().mean()
        )
        assert info["feature_l0_loss"] == pytest.approx(float(expected_feature.detach()), abs=1e-12)


def test_disabled_retention_loss_is_not_even_constructed(monkeypatch):
    """A disabled objective term is skipped, not evaluated then multiplied by zero."""
    import prototrim2.model.objective as objective_module

    def forbidden(*args, **kwargs):
        raise AssertionError("disabled retention loss was evaluated")

    monkeypatch.setattr(objective_module, "build_role_loss", forbidden)
    cfg = load_config(ROOT / "configs" / "ba2motifs.yaml")
    ff = next(s for s in load_stage_specs(cfg) if s.stage_id == "ff")
    model = _FixedForwardModel(feature_selection_enabled=False, num_classes=2)
    trainer = _trainer_with_fixed_forward(model, cfg)
    batch = SimpleNamespace(y=torch.tensor([0, 1]))
    loss, info = trainer._train_batch(
        batch, torch.optim.SGD(model.parameters(), lr=0.0), ff, epoch=1
    )
    assert torch.isfinite(loss)
    assert set(info) == {"ce"}
