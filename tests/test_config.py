"""Focused configuration tests: defaults, overrides, serialization, migration.

The effective-setting comparison loads the three reference YAML files and the
three concise ``configs/`` examples and compares everything the model and
trainer actually consume -- not the serialized YAML text.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import pytest

from prototrim2.config import config_to_dict, load_config, resolve_config
from prototrim2.training.stages import load_stage_specs

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("ba2motifs", "mutag", "spatial")


# ---------------------------------------------------------------------------
# Effective-setting comparison
# ---------------------------------------------------------------------------


def _encoder_effective(encoder) -> dict:
    payload = {
        "mode": encoder.mode,
        "last_n": encoder.last_n,
        "indices": tuple(encoder.indices),
    }
    # lr_scale only matters when the encoder exposes trainable layers.
    if encoder.mode != "frozen":
        payload["lr_scale"] = encoder.lr_scale
    return payload


def _objective_effective(objective: dict) -> dict:
    def payload(value):
        if value is None or not hasattr(value, "__dataclass_fields__"):
            return value
        return asdict(value)

    return {key: payload(value) for key, value in objective.items()}


def _stage_effective(spec, config) -> dict:
    return {
        "stage_id": spec.stage_id,
        "instance_mask": spec.instance_mask,
        "prototype_mask": spec.prototype_mask,
        "epochs": spec.epochs,
        "trainable": dict(spec.trainable),
        "context_encoder": _encoder_effective(spec.context_encoder),
        "rationale_encoder": _encoder_effective(spec.rationale_encoder),
        "context_batch_norm": asdict(spec.context_batch_norm),
        "rationale_batch_norm": asdict(spec.rationale_batch_norm),
        "objective": _objective_effective(spec.objective),
        "optimizer": {
            "learning_rate": spec.optimizer.get(
                "learning_rate", config.optimizer.learning_rate
            ),
            "weight_decay": spec.optimizer.get(
                "weight_decay", config.optimizer.weight_decay
            ),
            "scheduler": spec.optimizer.get("scheduler"),
        },
        "checkpoint": dict(spec.checkpoint),
        "lr_scale": dict(spec.lr_scale),
    }


def _effective(config) -> dict:
    """Everything the model and trainer consume, normalized."""
    return {
        "dataset": {
            "name": config.dataset.name,
            "ego_hops": config.dataset.ego_hops,
            "split_seed": config.dataset.split_seed,
            "split_policy": config.dataset.split_policy,
            "content_sha256": config.dataset.content_sha256,
            "ba2motifs": (
                None
                if config.dataset.ba2motifs is None
                else asdict(config.dataset.ba2motifs)
            ),
            "simulation": (
                None
                if config.dataset.simulation is None
                else asdict(config.dataset.simulation)
            ),
            "simulation_v4": (
                None
                if config.dataset.simulation_v4 is None
                else asdict(config.dataset.simulation_v4)
            ),
        },
        "model": {
            "task": config.model.task,
            "context_encoder": asdict(config.model.context_encoder),
            "rationale_encoder": asdict(config.model.rationale_encoder),
            "prototypes": {
                "k_per_class": config.model.prototypes.k_per_class,
                "self_match": config.model.prototypes.self_match,
                "selection": {
                    "strategy": config.model.prototypes.selection.strategy,
                    "seed": config.model.prototypes.selection.seed,
                    "refresh_at": [
                        asdict(event)
                        for event in config.model.prototypes.selection.refresh_at
                    ],
                    "refresh_after_best": list(
                        config.model.prototypes.selection.refresh_after_best
                    ),
                },
            },
            "similarity": asdict(config.model.similarity),
            "aggregation": asdict(config.model.aggregation),
            "structural_features": asdict(config.model.structural_features),
            "feature_selection": asdict(config.model.feature_selection),
            "masking": asdict(config.model.masking),
        },
        "optimizer": asdict(config.optimizer),
        "training": {
            "seed": config.training.seed,
            "batch_size": config.training.batch_size,
            "iterations_per_epoch": config.training.iterations_per_epoch,
            "eval_batch_size": config.training.eval_batch_size,
            "device": config.training.device,
            # training.epochs and training.scheduler are not read by the
            # trainer when explicit stages are given; the control run kind
            # reads them, but none of the three experiments is a control.
        },
        "stages": [_stage_effective(spec, config) for spec in load_stage_specs(config)],
        "reporting_enabled": config.reporting.enabled,
        "run": asdict(config.run),
    }


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_concise_configs_match_reference_effective_settings(name):
    reference = load_config(ROOT / "references" / name / "config.yaml")
    concise = load_config(ROOT / "configs" / f"{name}.yaml")
    assert _effective(concise) == _effective(reference)


# ---------------------------------------------------------------------------
# Defaults and overrides
# ---------------------------------------------------------------------------


def _stage(**overrides) -> dict:
    stage = {
        "stage_id": "ff",
        "instance_mask": "full",
        "prototype_mask": "full",
        "epochs": 1,
    }
    stage.update(overrides)
    return stage


def _base_config() -> dict:
    return {
        "schema_version": 3,
        "dataset": {"name": "mutag"},
        "model": {
            "task": "graph_classification",
            "semantics_version": "six_step_v1",
            "context_encoder": {"type": "gin", "hidden_dim": 8, "num_layers": 2},
            "prototypes": {"k_per_class": 2, "selection": {"strategy": "random"}},
            "similarity": {"type": "cosine"},
            "aggregation": {"type": "nonnegative"},
        },
        "optimizer": {"type": "safe_adam", "learning_rate": 0.01},
        "training": {"stages": [_stage()]},
    }


def test_core_defaults_resolve():
    config = resolve_config(_base_config())
    stage = config.training.stages[0]
    assert config.dataset.root == "data"
    assert config.dataset.split_policy == "example_stratified"
    assert config.model.rationale_encoder.hidden_dim == 8
    assert config.model.rationale_encoder.initialization == (
        "from_context_at_first_masked_stage"
    )
    assert config.model.similarity.type == "cosine"
    assert config.model.aggregation.type == "nonnegative"
    assert stage.checkpoint == config.training.checkpoint
    assert not any(asdict(stage.trainable).values())
    assert stage.context_batch_norm.affine == "frozen"
    assert stage.optimizer.scheduler is None
    assert stage.lr_scale.predictor == 1.0


def test_stage_checkpoint_inherits_global_and_can_override():
    raw = _base_config()
    raw["training"]["checkpoint"] = {
        "selection_metric": "validation_ce",
        "selection_mode": "min",
    }
    raw["training"]["stages"] = [
        _stage(stage_id="inherit"),
        _stage(
            stage_id="override",
            checkpoint={"predictive_metric": "ff_ce", "predictive_mode": "min"},
        ),
    ]
    config = resolve_config(raw)
    inherited, overridden = config.training.stages
    assert inherited.checkpoint.selection_metric == "validation_ce"
    assert inherited.checkpoint.selection_mode == "min"
    # A stage block is a complete override, not a field-wise merge.
    assert overridden.checkpoint.predictive_metric == "ff_ce"
    assert overridden.checkpoint.predictive_mode == "min"
    assert overridden.checkpoint.selection_metric == "validation_balanced_accuracy"


def test_missing_optional_fields_are_deterministic():
    first = config_to_dict(resolve_config(_base_config()))
    second = config_to_dict(resolve_config(copy.deepcopy(_base_config())))
    assert first == second
    # The encoder block configures both shared encoders unless overridden.
    explicit = _base_config()
    explicit["model"]["rationale_encoder"] = {
        "type": "gin",
        "hidden_dim": 8,
        "num_layers": 2,
    }
    assert (
        resolve_config(explicit).model.rationale_encoder
        == resolve_config(_base_config()).model.rationale_encoder
    )


@pytest.mark.parametrize(
    "mutate,message",
    [
        (
            lambda raw: raw["model"].update(bogus_option=1),
            "unexpected field",
        ),
        (
            lambda raw: raw["training"]["stages"][0].update(instance_mask="sometimes"),
            "must be 'full' or 'learned'",
        ),
        (
            lambda raw: raw["training"]["stages"][0].update(
                optimizer={"type": "safe_sgd"}
            ),
            "stage-level optimizer type overrides are not supported",
        ),
        (
            lambda raw: raw["model"].update(similarity={"type": "node_ot"}),
            "no similarity geometry implements it",
        ),
        (
            lambda raw: raw["model"]["prototypes"]["selection"].update(
                barycenter_diverse={"bank_lambda_b": 0.5}
            ),
            "barycenter_diverse was removed",
        ),
    ],
)
def test_invalid_or_unsupported_options_fail_early(mutate, message):
    raw = _base_config()
    mutate(raw)
    with pytest.raises(ValueError, match=message):
        resolve_config(raw)


# ---------------------------------------------------------------------------
# Serialization and legacy compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_resolved_config_round_trips(name):
    config = load_config(ROOT / "references" / name / "config.yaml")
    payload = config_to_dict(config)
    assert payload == config_to_dict(resolve_config(payload))
    # Fully resolved: stage checkpoint policy is materialized in the payload.
    for stage in payload["training"]["stages"]:
        assert stage["checkpoint"] is not None


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_legacy_reference_configs_still_load(name):
    config = load_config(ROOT / "references" / name / "config.yaml")
    assert config.schema_version == 3
    assert config.training.stages


def test_advanced_controls_example_loads():
    config = load_config(ROOT / "configs" / "advanced_stage_controls.yaml")
    assert [stage.stage_id for stage in config.training.stages] == ["ff", "mf"]
    assert config.optimizer.warmup_stages == ("mf",)
    assert config.training.stages[0].context_encoder.mode == "last_n"
    assert config.training.stages[1].objective.prototype_terms is not None
