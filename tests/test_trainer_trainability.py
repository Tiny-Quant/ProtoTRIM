"""Stage trainability and BatchNorm rules using the actual trainer.

Uses the actual prototrim2.trainer functions and real architecture/configuration; no dataset loading,
prototype initialization, optimizer step, training loop, or archived weights.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from prototrim2.config import TRAINABLE_GROUPS, load_config
from prototrim2.model.core import ProtoTRIM2
from prototrim2.training.stages import (
    BatchNormMode,
    EncoderTrainability,
    load_stage_specs,
)
from prototrim2.training.trainer import _configure_bn_mode, _configure_trainability

ROOT = Path(__file__).resolve().parents[1]

# Independent expectations transcribed from the three frozen configurations.
EXPECTED_GROUPS = {
    "ba2motifs": {
        "ff": {"context_encoder", "predictor"},
        "mf": {"rationale_encoder", "instance_masker", "predictor"},
        "mm": {"rationale_encoder", "instance_masker", "prototype_masker", "predictor"},
    },
    "mutag": {
        "ff": {"context_encoder", "predictor"},
        "mf": {"rationale_encoder", "instance_masker", "predictor"},
        "mm": {"rationale_encoder", "instance_masker", "prototype_masker", "predictor"},
    },
    "spatial": {
        "ff": {"context_encoder", "predictor"},
        "joint": {
            "rationale_encoder", "instance_masker", "prototype_masker",
            "feature_selector", "predictor",
        },
    },
}

# The values match the three frozen datasets; construction needs no dataset files.
MODEL_DIMENSIONS = {
    "ba2motifs": (10, None, 2),
    "mutag": (7, 4, 2),
    "spatial": (256, None, 3),
}


def _make_model(dataset: str):
    cfg = load_config(ROOT / "configs" / f"{dataset}.yaml")
    input_dim, edge_dim, num_classes = MODEL_DIMENSIONS[dataset]
    model = ProtoTRIM2(
        input_dim=input_dim,
        edge_dim=edge_dim,
        num_classes=num_classes,
        config=cfg.model,
    )
    return model, load_stage_specs(cfg)


def _apply(model, stage):
    # This is the archived trainer's order; configure_stage also performs
    # one-time rationale encoder initialization at the first masked stage.
    model.train()
    model.configure_stage(stage)
    _configure_trainability(model, stage)
    _configure_bn_mode(model, stage.context_batch_norm, stage.rationale_batch_norm)


def _batch_norms(encoder):
    return [module for module in encoder.modules() if isinstance(module, nn.BatchNorm1d)]


@pytest.mark.parametrize("dataset", ("ba2motifs", "mutag", "spatial"))
def test_archived_stages_freeze_exact_parameter_groups(dataset):
    model, stages = _make_model(dataset)
    assert {stage.stage_id for stage in stages} == set(EXPECTED_GROUPS[dataset])
    for stage in stages:
        expected = EXPECTED_GROUPS[dataset][stage.stage_id]
        assert {name for name, enabled in stage.trainable.items() if enabled} == expected
        _apply(model, stage)

        # Every trainable parameter must belong to exactly one named group.
        owner_ids = {}
        for name in TRAINABLE_GROUPS:
            group_parameters = model.stage_parameters(name)
            for parameter in group_parameters:
                assert id(parameter) not in owner_ids, (
                    "shared parameter across groups", name, owner_ids.get(id(parameter))
                )
                owner_ids[id(parameter)] = name
                assert parameter.requires_grad == (name in expected), (
                    dataset, stage.stage_id, name
                )
        assert {id(parameter) for parameter in model.parameters()} == set(owner_ids)
        assert {owner_ids[id(parameter)] for parameter in model.parameters()
                if parameter.requires_grad} == expected

        # Running-stat state and BN affine gradients are independently checked.
        for name, encoder, mode in (
            ("context_encoder", model.context_encoder, stage.context_batch_norm),
            ("rationale_encoder", model.rationale_encoder, stage.rationale_batch_norm),
        ):
            bns = _batch_norms(encoder)
            assert bns
            for bn in bns:
                assert bn.training == mode.stats_train
                for parameter in (bn.weight, bn.bias):
                    assert parameter.requires_grad == (
                        name in expected and mode.affine_train
                    )


def test_encoder_layer_index_modes_are_mathematically_correct():
    def mode(kind, *, last_n=0, indices=()):
        return EncoderTrainability(kind, last_n, tuple(indices), 1.0)

    assert mode("all").layer_indices(4) == (0, 1, 2, 3)
    assert mode("frozen").layer_indices(4) == ()
    assert mode("last_n", last_n=2).layer_indices(4) == (2, 3)
    assert mode("indices", indices=(3, 1, 3)).layer_indices(4) == (1, 3)
    with pytest.raises(ValueError, match="exceeds"):
        mode("last_n", last_n=5).layer_indices(4)
    with pytest.raises(ValueError, match="out-of-range"):
        mode("indices", indices=(4,)).layer_indices(4)


def test_partial_context_encoder_freezes_unselected_blocks():
    model, stages = _make_model("ba2motifs")
    ff = stages[0]
    assert ff.stage_id == "ff"
    n = len(model.context_encoder.blocks)
    assert n >= 2

    for kind, kwargs, selected in (
        ("last_n", {"last_n": 1}, {n - 1}),
        ("indices", {"indices": (0, n - 1)}, {0, n - 1}),
        ("frozen", {}, set()),
    ):
        trainability = EncoderTrainability(
            mode=kind,
            last_n=kwargs.get("last_n", 0),
            indices=kwargs.get("indices", ()),
            lr_scale=1.0,
        )
        modified = replace(ff, context_encoder=trainability)
        _apply(model, modified)
        for i, block in enumerate(model.context_encoder.blocks):
            assert all(p.requires_grad == (i in selected) for p in block.parameters())
        assert all(p.requires_grad for p in model.stage_parameters("predictor"))


def test_bn_affine_and_running_statistics_are_independent():
    model, stages = _make_model("ba2motifs")
    ff = stages[0]
    bn = _batch_norms(model.context_encoder)[0]

    # Update running means, but freeze affine gamma/beta.
    stats_only = replace(
        ff,
        context_batch_norm=BatchNormMode(affine_train=False, stats_train=True),
    )
    _apply(model, stats_only)
    assert bn.training
    assert not bn.weight.requires_grad and not bn.bias.requires_grad
    old_count = int(bn.num_batches_tracked)
    bn(torch.randn(16, bn.num_features) + 4)
    assert int(bn.num_batches_tracked) == old_count + 1

    # Affine gamma/beta update, but running statistics remain frozen.
    affine_only = replace(
        ff,
        context_batch_norm=BatchNormMode(affine_train=True, stats_train=False),
    )
    _apply(model, affine_only)
    assert not bn.training
    assert bn.weight.requires_grad and bn.bias.requires_grad
    old_count = int(bn.num_batches_tracked)
    bn(torch.randn(16, bn.num_features) + 4)
    assert int(bn.num_batches_tracked) == old_count


def test_spatial_stage_transition_resets_feature_selector_flags():
    model, stages = _make_model("spatial")
    ff, joint = stages
    assert (ff.stage_id, joint.stage_id) == ("ff", "joint")
    assert model.stage_parameters("feature_selector")

    for stage, expected in (
        (ff, False),
        (joint, True),
        (ff, False),
        (joint, True),
    ):
        _apply(model, stage)
        assert all(p.requires_grad == expected
                   for p in model.stage_parameters("feature_selector"))
        assert all(p.requires_grad == (not expected)
                   for p in model.stage_parameters("context_encoder"))
