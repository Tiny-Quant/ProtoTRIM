"""Strict Phase 2 ProtoTRIM2 configuration.

The config schema is frozen and accepts only the options required for the
Phase 2 hard-edge masked prototype model.  Unsupported values fail validation
loudly.  Phase 1 configs remain loadable as a single FF stage.
"""

from __future__ import annotations

import math
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml

TASKS = ("graph_classification", "node_classification")
RUN_KINDS = ("prototrim", "encoder_linear_control")
RUN_PURPOSES = ("canonical_experiment", "compute_smoke")

#: Dataset name -> the single task that dataset defines.
#: ``synthetic_smoke*`` entries are in-process mathematical smoke fixtures; the
#: dataset loader rejects them so they can never become a scientific result.
DATASET_TASKS = {
    "mutag": "graph_classification",
    "ba2motifs": "graph_classification",
    "spatial_niche_v0": "node_classification",
    "spatial_niche_v4_clean": "node_classification",
    "synthetic_smoke": "graph_classification",
    "synthetic_smoke_node": "node_classification",
}
DATASET_NAMES = tuple(DATASET_TASKS)
SYNTHETIC_DATASET_NAMES = ("synthetic_smoke", "synthetic_smoke_node")

ENCODER_TYPES = ("gin", "gine")
FEATURE_SELECTION_METHODS = ("hard_concrete",)
FEATURE_SELECTION_SCOPES = ("instance",)
FEATURE_CONDITIONING_TYPES = ("target_context",)
PROTOTYPE_SELECTION_STRATEGIES = ("random", "encoded", "updated", "barycenter_diverse")
SIMILARITY_TYPES = ("cosine", "sqeuclidean", "node_ot", "fgw")
NODE_OT_MODES = ("balanced", "unbalanced")
AGGREGATION_TYPES = ("mean", "nonnegative", "normalized")
MASK_STATES = ("full", "learned")
RETENTION_LOSS_TYPES = ("none", "probability_mass", "bernoulli_kl")
SCHEDULE_TYPES = ("constant", "linear", "step")
ENCODER_TRAINABILITY_MODES = ("frozen", "all", "last_n", "indices")
CHECKPOINT_MODES = ("min", "max")
BATCH_NORM_MODES = ("train", "frozen")
SELF_MATCH_MODES = ("allowed", "excluded_at_train")
OPTIMIZER_TYPES = ("adam", "safe_adam", "safe_rmsprop", "safe_sgd")
#: State-safe optimizers keep their state in float64 (see ``prototrim2.optim``).
DISTANCE_SOURCES = ("prediction",)

#: The six six_step_v1 stage trainability groups.
TRAINABLE_GROUPS = (
    "context_encoder",
    "rationale_encoder",
    "instance_masker",
    "prototype_masker",
    "feature_selector",
    "predictor",
)

#: Canonical registry of every finite configuration enum.
#:
#: This is the single source of truth the smoke coverage contract mirrors:
#: ``smoke/contracts.py`` must declare a dimension for every key here, and
#: name a passing smoke case for every value.  Adding an enum value or a new
#: enum without smoke evidence therefore fails the suite (plan R12/F7.2).
CONFIG_ENUMS: dict[str, tuple[str, ...]] = {
    "task": TASKS,
    "run_kind": RUN_KINDS,
    "run_purpose": RUN_PURPOSES,
    "encoder": ENCODER_TYPES,
    "feature_selection_method": FEATURE_SELECTION_METHODS,
    "feature_selection_scope": FEATURE_SELECTION_SCOPES,
    "feature_conditioning": FEATURE_CONDITIONING_TYPES,
    "selection": PROTOTYPE_SELECTION_STRATEGIES,
    "similarity": SIMILARITY_TYPES,
    "node_ot_mode": NODE_OT_MODES,
    "aggregation": AGGREGATION_TYPES,
    "mask_state": MASK_STATES,
    "retention_loss": RETENTION_LOSS_TYPES,
    "schedule": SCHEDULE_TYPES,
    "encoder_trainability": ENCODER_TRAINABILITY_MODES,
    "checkpoint_mode": CHECKPOINT_MODES,
    "batch_norm": BATCH_NORM_MODES,
    "self_match": SELF_MATCH_MODES,
    "optimizer": OPTIMIZER_TYPES,
    "distance_source": DISTANCE_SOURCES,
}


@dataclass(frozen=True)
class EncoderConfig:
    type: str
    hidden_dim: int = 64
    num_layers: int = 5
    num_mlp_layers: int = 2
    trainable_eps: bool = False
    edge_dim: int | None = None

    def __post_init__(self) -> None:
        if self.type not in ENCODER_TYPES:
            raise ValueError(f"encoder.type must be 'gin' or 'gine', got {self.type!r}")
        if self.num_mlp_layers != 2:
            raise ValueError("encoder.num_mlp_layers must be 2")
        if self.trainable_eps is not False:
            raise ValueError("encoder.trainable_eps must be False")
        if self.type == "gine" and self.edge_dim is None:
            raise ValueError("encoder.edge_dim is required for gine")
        if self.type == "gin" and self.edge_dim is not None:
            raise ValueError("encoder.edge_dim must be None for gin")


@dataclass(frozen=True)
class RationaleEncoderConfig(EncoderConfig):
    initialization: str = "from_context_at_first_masked_stage"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.initialization != "from_context_at_first_masked_stage":
            raise ValueError(
                "model.rationale_encoder.initialization must be "
                "'from_context_at_first_masked_stage'"
            )


@dataclass(frozen=True)
class RefreshEventConfig:
    """One explicit discrete prototype-refresh event (plan C13).

    Resolved against the pair ``(stage_id, within-stage epoch)``.  There is no
    periodic / ``every_n_epochs`` refresh in Phase 1.
    """

    stage: str
    epoch: int

    def __post_init__(self) -> None:
        if not isinstance(self.stage, str) or not self.stage:
            raise ValueError("refresh_at[].stage must be a non-empty stage id")
        if self.epoch < 1:
            raise ValueError("refresh_at[].epoch must be >= 1 (one-based)")


@dataclass(frozen=True)
class BarycenterDiverseConfig:
    """Experimental fixed-support barycenter optimization and diversity rule."""

    lambda_b_grid: tuple[float, ...] = (0.25, 0.5, 1.0)
    bank_lambda_b: float = 0.5
    optimization_steps: int = 5
    learning_rate: float = 0.05
    pair_batch_size: int = 64

    def __post_init__(self) -> None:
        if not self.lambda_b_grid:
            raise ValueError("barycenter_diverse.lambda_b_grid must not be empty")
        if len(set(self.lambda_b_grid)) != len(self.lambda_b_grid):
            raise ValueError("barycenter_diverse.lambda_b_grid values must be unique")
        if any(value < 0 for value in self.lambda_b_grid):
            raise ValueError("barycenter_diverse.lambda_b_grid values must be non-negative")
        if self.bank_lambda_b not in self.lambda_b_grid:
            raise ValueError("barycenter_diverse.bank_lambda_b must be present in lambda_b_grid")
        if self.optimization_steps < 1:
            raise ValueError("barycenter_diverse.optimization_steps must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("barycenter_diverse.learning_rate must be positive")
        if self.pair_batch_size < 1:
            raise ValueError("barycenter_diverse.pair_batch_size must be >= 1")


@dataclass(frozen=True)
class PrototypeSelectionConfig:
    """Prototype parent selection (plan C12/C13/C14).

    Initial parents are ALWAYS seeded-random real class-matched training
    examples; no geometry is consulted at initialization.  Geometry-based
    medoid selection happens only at the explicit ``refresh_at`` events.
    """

    strategy: str
    seed: int = 0
    geometry: str = "comparison"
    algorithm: str = "pam_build_swap"
    symmetry_atol: float = 1e-10
    refresh_at: tuple[RefreshEventConfig, ...] = ()
    refresh_after_best: tuple[str, ...] = ()
    barycenter_diverse: BarycenterDiverseConfig | None = None

    def __post_init__(self) -> None:
        if self.strategy not in PROTOTYPE_SELECTION_STRATEGIES:
            raise ValueError(
                f"model.prototypes.selection.strategy must be 'random', 'encoded', "
                f"'updated', or 'barycenter_diverse', got {self.strategy!r}"
            )
        if self.geometry != "comparison":
            raise ValueError("model.prototypes.selection.geometry must be 'comparison'")
        if self.strategy == "barycenter_diverse":
            if self.algorithm != "barycenter_diverse_v1":
                raise ValueError("barycenter_diverse requires algorithm='barycenter_diverse_v1'")
            if self.barycenter_diverse is None:
                raise ValueError(
                    "barycenter_diverse requires explicit barycenter_diverse configuration"
                )
            if len(self.refresh_at) != 1:
                raise ValueError(
                    "barycenter_diverse compute smokes require exactly one explicit "
                    "update event in refresh_at"
                )
        else:
            if self.algorithm != "pam_build_swap":
                raise ValueError(
                    "canonical selection strategies require algorithm='pam_build_swap'"
                )
            if self.barycenter_diverse is not None:
                raise ValueError(
                    "barycenter_diverse config is only valid with strategy='barycenter_diverse'"
                )
        if self.symmetry_atol < 0:
            raise ValueError("model.prototypes.selection.symmetry_atol must be non-negative")
        refresh_count = len(self.refresh_at) + len(self.refresh_after_best)
        if len(set(self.refresh_after_best)) != len(self.refresh_after_best):
            raise ValueError("refresh_after_best stage IDs must be unique")
        if self.strategy == "random" and refresh_count:
            raise ValueError(
                "model.prototypes.selection.strategy='random' must not set refresh events"
            )
        if self.strategy == "encoded" and refresh_count != 1:
            raise ValueError(
                "model.prototypes.selection.strategy='encoded' requires exactly one "
                f"refresh event, got {refresh_count}"
            )
        if self.strategy == "updated" and not refresh_count:
            raise ValueError(
                "model.prototypes.selection.strategy='updated' requires at least one refresh event"
            )
        seen: set[tuple[str, int]] = set()
        for event in self.refresh_at:
            key = (event.stage, int(event.epoch))
            if key in seen:
                raise ValueError(f"duplicate refresh_at event {key}")
            seen.add(key)


@dataclass(frozen=True)
class PrototypesConfig:
    k_per_class: int
    selection: PrototypeSelectionConfig
    self_match: str = "excluded_at_train"

    def __post_init__(self) -> None:
        if self.k_per_class < 1:
            raise ValueError("model.prototypes.k_per_class must be >= 1")
        if self.self_match not in SELF_MATCH_MODES:
            raise ValueError(
                "model.prototypes.self_match must be 'excluded_at_train' or 'allowed'"
            )


@dataclass(frozen=True)
class NodeOTConfig:
    """Entropic node-level OT (plan C6).

    ``balanced``   hard marginals; d = <T,M> + eps*Omega(T).
    ``unbalanced`` KL-relaxed marginals; d is the FULL discrepancy
                   <T,M> + tau*KL(T1||a) + tau*KL(T^T1||b) + eps*Omega(T),
                   because raw transport cost alone is confounded by the
                   amount of transported mass.
    """

    mode: str = "balanced"
    epsilon: float = 0.05
    tau: float | None = None
    max_iterations: int = 100
    tolerance: float = 1.0e-6
    expose_hungarian: bool = False

    def __post_init__(self) -> None:
        if self.mode not in NODE_OT_MODES:
            raise ValueError(
                f"model.similarity.node_ot.mode must be one of {NODE_OT_MODES}, got {self.mode!r}"
            )
        if self.epsilon <= 0:
            raise ValueError("model.similarity.node_ot.epsilon must be positive")
        if self.mode == "balanced" and self.tau is not None:
            raise ValueError("model.similarity.node_ot.tau is forbidden when mode='balanced'")
        if self.mode == "unbalanced" and self.tau is None:
            raise ValueError("model.similarity.node_ot.tau is required when mode='unbalanced'")
        if self.tau is not None and self.tau <= 0:
            raise ValueError("model.similarity.node_ot.tau must be positive")
        if self.max_iterations < 1:
            raise ValueError("model.similarity.node_ot.max_iterations must be >= 1")
        if self.tolerance <= 0:
            raise ValueError("model.similarity.node_ot.tolerance must be positive")


@dataclass(frozen=True)
class FGWStructureCostConfig:
    """Normalized capped geodesic structure (plan C8).

    ``C_uv = min(sp(u,v), max_hops) / max_hops``; unreachable or beyond the
    cap maps to exactly ``1.0``.  The cap is a single global constant, never
    per-graph: a per-graph normaliser would put ``C_I`` and ``C_P`` on
    different scales and corrupt the entrywise ``L(C_I, C_P)`` comparison.
    """

    max_hops: int = 3

    def __post_init__(self) -> None:
        if self.max_hops < 1:
            raise ValueError("model.similarity.fgw.structure_cost.max_hops must be >= 1")


@dataclass(frozen=True)
class FGWConfig:
    """Fused Gromov-Wasserstein (plan C9).  ``alpha`` is a constant, never learned."""

    alpha: float = 0.5
    outer_iterations: int = 10
    inner: NodeOTConfig = field(default_factory=NodeOTConfig)
    structure_cost: FGWStructureCostConfig = field(default_factory=FGWStructureCostConfig)

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("model.similarity.fgw.alpha must be in [0, 1]")
        if self.outer_iterations < 1:
            raise ValueError("model.similarity.fgw.outer_iterations must be >= 1")
        # Phase 2: balanced inner solve only.  An unbalanced inner solve would
        # produce a relaxed plan whose marginal penalties are omitted from the
        # reported FGW distance -- an incomplete objective.
        if self.inner.mode != "balanced":
            raise ValueError(
                "model.similarity.fgw.inner.mode must be 'balanced'; "
                "unbalanced FGW is not implemented in Phase 2, and an "
                "unbalanced inner solve would omit its KL marginal penalties "
                f"from the FGW distance (got {self.inner.mode!r})"
            )


@dataclass(frozen=True)
class SimilarityConfig:
    """Prototype similarity geometry (plan C3)."""

    type: str = "cosine"
    node_ot: NodeOTConfig | None = None
    fgw: FGWConfig | None = None

    def __post_init__(self) -> None:
        if self.type not in SIMILARITY_TYPES:
            raise ValueError(
                f"model.similarity.type must be one of {SIMILARITY_TYPES}, got {self.type!r}"
            )
        if self.type == "node_ot" and self.node_ot is None:
            raise ValueError("model.similarity.node_ot is required for type='node_ot'")
        if self.type != "node_ot" and self.node_ot is not None:
            raise ValueError("model.similarity.node_ot is only valid for type='node_ot'")
        if self.type == "fgw" and self.fgw is None:
            raise ValueError("model.similarity.fgw is required for type='fgw'")
        if self.type != "fgw" and self.fgw is not None:
            raise ValueError("model.similarity.fgw is only valid for type='fgw'")


@dataclass(frozen=True)
class AggregationConfig:
    """Similarity-only score aggregation (plan C20)."""

    type: str = "nonnegative"

    def __post_init__(self) -> None:
        if self.type not in AGGREGATION_TYPES:
            raise ValueError(
                f"model.aggregation.type must be one of {AGGREGATION_TYPES}, got {self.type!r}"
            )


@dataclass(frozen=True)
class StructuralMaskingConfig:
    hidden_dim: int = 64
    init_retention: float = 0.9
    tau: float = 1.0

    def __post_init__(self) -> None:
        if self.hidden_dim < 1:
            raise ValueError("model.masking.structural.hidden_dim must be >= 1")
        if not 0.0 < self.init_retention < 1.0:
            raise ValueError("model.masking.structural.init_retention must be in (0, 1)")
        if self.tau <= 0:
            raise ValueError("model.masking.structural.tau must be positive")


@dataclass(frozen=True)
class StructuralFeaturesConfig:
    """Optional pre-mask structural augmentation for the context encoder."""

    enabled: bool = False
    features: tuple[str, ...] = ("degree", "clustering", "core_number")

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("model.structural_features.enabled must be boolean")
        if tuple(self.features) != ("degree", "clustering", "core_number"):
            raise ValueError(
                "model.structural_features.features is fixed to "
                "('degree', 'clustering', 'core_number')"
            )
        object.__setattr__(self, "features", tuple(self.features))


@dataclass(frozen=True)
class FeatureSelectionConfig:
    """Shared target-context-conditioned sparse raw-feature selection."""

    enabled: bool = False
    method: str = "hard_concrete"
    scope: str = "instance"
    conditioning: str = "target_context"
    apply_to: str = "raw_node_features"
    shared_across_roles: bool = True
    hidden_dim: int = 32
    regularization_weight: float = 0.0
    instance_weight: float = 0.5
    prototype_weight: float = 0.5
    initialization_retention: float = 0.9
    beta: float = 2.0 / 3.0
    gamma: float = -0.1
    zeta: float = 1.1
    deterministic_rule: str = "posterior_median_nonzero"

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("model.feature_selection.enabled must be boolean")
        if self.method != "hard_concrete":
            raise ValueError("model.feature_selection.method must be 'hard_concrete'")
        if self.scope != "instance":
            raise ValueError("model.feature_selection.scope must be 'instance'")
        if self.conditioning != "target_context":
            raise ValueError("model.feature_selection.conditioning must be 'target_context'")
        if self.apply_to != "raw_node_features":
            raise ValueError("model.feature_selection.apply_to must be 'raw_node_features'")
        if self.shared_across_roles is not True:
            raise ValueError("model.feature_selection.shared_across_roles must be true")
        if self.hidden_dim < 1:
            raise ValueError("model.feature_selection.hidden_dim must be >= 1")
        if self.regularization_weight < 0:
            raise ValueError("model.feature_selection.regularization_weight must be non-negative")
        if self.instance_weight < 0 or self.prototype_weight < 0:
            raise ValueError("feature-selection role weights must be non-negative")
        if not math.isclose(self.instance_weight + self.prototype_weight, 1.0):
            raise ValueError(
                "model.feature_selection instance_weight + prototype_weight must equal 1"
            )
        if not 0.0 < self.initialization_retention < 1.0:
            raise ValueError("model.feature_selection.initialization_retention must be in (0, 1)")
        if self.beta <= 0 or self.gamma >= 0 or self.zeta <= 1:
            raise ValueError("Hard-Concrete parameters require beta>0, gamma<0, zeta>1")
        if self.deterministic_rule != "posterior_median_nonzero":
            raise ValueError(
                "model.feature_selection.deterministic_rule must be 'posterior_median_nonzero'"
            )


@dataclass(frozen=True)
class MaskingConfig:
    """Canonical independent edge-structural masking parameters."""

    structural: StructuralMaskingConfig = field(default_factory=StructuralMaskingConfig)


@dataclass(frozen=True)
class ScheduleConfig:
    type: str
    value: float | None = None
    start: float | None = None
    end: float | None = None
    start_epoch: int | None = None
    end_epoch: int | None = None
    points: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.type not in SCHEDULE_TYPES:
            raise ValueError(
                f"schedule.type must be 'constant', 'linear', or 'step', got {self.type!r}"
            )
        if self.type == "constant":
            if self.value is None:
                raise ValueError("constant schedule requires 'value'")
            if (
                self.start is not None
                or self.end is not None
                or self.start_epoch is not None
                or self.end_epoch is not None
                or self.points
            ):
                raise ValueError("constant schedule only accepts 'value'")
        elif self.type == "linear":
            if (
                self.start is None
                or self.end is None
                or self.start_epoch is None
                or self.end_epoch is None
            ):
                raise ValueError(
                    "linear schedule requires 'start', 'end', 'start_epoch', 'end_epoch'"
                )
            if self.start_epoch < 1 or self.end_epoch < self.start_epoch:
                raise ValueError("linear schedule requires 1 <= start_epoch <= end_epoch")
            if self.value is not None or self.points:
                raise ValueError("linear schedule does not accept 'value' or 'points'")
        elif self.type == "step":
            if not self.points:
                raise ValueError("step schedule requires non-empty 'points'")
            if self.points[0].get("epoch", 1) != 1:
                raise ValueError("step schedule must start at epoch 1")
            seen = set()
            for point in self.points:
                epoch = point.get("epoch")
                value = point.get("value")
                if epoch is None or value is None:
                    raise ValueError("step schedule points require 'epoch' and 'value'")
                if epoch in seen:
                    raise ValueError(f"duplicate epoch in step schedule: {epoch}")
                seen.add(epoch)


@dataclass(frozen=True)
class RetentionLossConfig:
    type: str
    weight: ScheduleConfig
    target: ScheduleConfig | None = None

    def __post_init__(self) -> None:
        if self.type not in RETENTION_LOSS_TYPES:
            raise ValueError(
                "retention.type must be 'probability_mass', 'bernoulli_kl', or "
                f"'none', got {self.type!r}"
            )
        if self.type == "probability_mass" and self.target is not None:
            raise ValueError("probability_mass retention has no target; use weight schedule only")
        if self.type == "bernoulli_kl" and self.target is None:
            raise ValueError("bernoulli_kl retention requires a target schedule")


@dataclass(frozen=True)
class RoleLossConfig:
    """Per-role structural edge-retention objective."""

    retention: RetentionLossConfig | None = None


@dataclass(frozen=True)
class PrototypeTermConfig:
    """One ProtGNN-style auxiliary term.  Absent weight => term not computed."""

    weight: ScheduleConfig | None = None


#: Prototype distance geometries for which a separation margin has been
#: explicitly calibrated.  ``m_sep = 0.5`` is calibrated against cosine
#: distance ``d = 1 - cos in [0, 2]``; the OT/FGW geometries have entirely
#: different scales (transport cost plus entropic and KL marginal penalties),
#: so silently reusing a cosine margin there would change the term's effective
#: strength by an unknown factor and confound a geometry comparison with a
#: loss-weight change.
SEPARATION_CALIBRATED_GEOMETRIES = ("cosine",)


@dataclass(frozen=True)
class SeparationTermConfig:
    """Bounded margin-hinge separation.

        L_sep = (1/N) sum_i [ margin - min_{c != y_i, k} d_ick ]_+

    ``margin`` is distance-geometry specific and is therefore REQUIRED
    whenever separation is enabled.  There is no default, so the value always
    appears in the resolved config and always enters the experiment signature.
    """

    weight: ScheduleConfig | None = None
    margin: float | None = None
    margin_calibrated_for: str | None = None

    def __post_init__(self) -> None:
        if self.weight is None:
            if self.margin is not None:
                raise ValueError("prototype_terms.separation.margin requires a weight")
            return
        if self.margin is None:
            raise ValueError(
                "prototype_terms.separation.margin is required whenever "
                "separation is enabled; it is distance-geometry specific and "
                "has no safe default"
            )
        if not float(self.margin) > 0.0:
            raise ValueError(
                f"prototype_terms.separation.margin must be positive, got {self.margin}"
            )
        if (
            self.margin_calibrated_for is not None
            and self.margin_calibrated_for not in SIMILARITY_TYPES
        ):
            raise ValueError(
                "prototype_terms.separation.margin_calibrated_for must name a "
                f"similarity type in {SIMILARITY_TYPES}, "
                f"got {self.margin_calibrated_for!r}"
            )


@dataclass(frozen=True)
class DiversityTermConfig:
    weight: ScheduleConfig | None = None
    s_max: float = 0.8

    def __post_init__(self) -> None:
        if not -1.0 <= self.s_max <= 1.0:
            raise ValueError("diversity.s_max must be in [-1, 1]")


@dataclass(frozen=True)
class PrototypeTermsConfig:
    """Clustering / separation / diversity (plan C15/C16)."""

    clustering: PrototypeTermConfig | None = None
    separation: SeparationTermConfig | None = None
    diversity: DiversityTermConfig | None = None
    distance_source: str = "prediction"

    def __post_init__(self) -> None:
        if self.distance_source not in DISTANCE_SOURCES:
            raise ValueError(
                f"prototype_terms.distance_source must be one of {DISTANCE_SOURCES}, "
                f"got {self.distance_source!r}"
            )


@dataclass(frozen=True)
class LossConfig:
    ce_weight: float = 1.0
    instance: RoleLossConfig = field(default_factory=lambda: RoleLossConfig())
    prototype: RoleLossConfig = field(default_factory=lambda: RoleLossConfig())
    prototype_terms: PrototypeTermsConfig | None = None

    def __post_init__(self) -> None:
        if self.ce_weight < 0:
            raise ValueError("loss.ce_weight must be non-negative")


@dataclass(frozen=True)
class ModelConfig:
    task: str
    context_encoder: EncoderConfig
    rationale_encoder: RationaleEncoderConfig
    prototypes: PrototypesConfig
    similarity: SimilarityConfig
    aggregation: AggregationConfig
    semantics_version: str = "six_step_v1"
    structural_features: StructuralFeaturesConfig = field(default_factory=StructuralFeaturesConfig)
    feature_selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"model.task must be one of {TASKS}, got {self.task!r}")
        if self.semantics_version != "six_step_v1":
            raise ValueError("model.semantics_version must be 'six_step_v1'")
        if self.context_encoder.hidden_dim != self.rationale_encoder.hidden_dim:
            raise ValueError("context_encoder and rationale_encoder hidden_dim must match")
        if self.context_encoder.num_layers != self.rationale_encoder.num_layers:
            raise ValueError("context_encoder and rationale_encoder num_layers must match")
        if self.context_encoder.num_mlp_layers != self.rationale_encoder.num_mlp_layers:
            raise ValueError("context_encoder and rationale_encoder num_mlp_layers must match")
        if self.context_encoder.type != self.rationale_encoder.type:
            raise ValueError("context_encoder and rationale_encoder types must match")
        if self.context_encoder.edge_dim != self.rationale_encoder.edge_dim:
            raise ValueError("context_encoder and rationale_encoder edge_dim must match")
        if self.feature_selection.enabled and self.task != "node_classification":
            raise ValueError(
                "model.feature_selection.enabled is supported only for rooted "
                "node-classification examples"
            )


@dataclass(frozen=True)
class OptimizerConfig:
    type: str = "adam"
    learning_rate: float = 0.01
    weight_decay: float = 0.0
    #: RMSprop smoothing constant (``safe_rmsprop`` only; ``None`` means 0.99).
    alpha: float | None = None
    #: SGD momentum (``safe_sgd`` only; ``None`` means 0.9).
    momentum: float | None = None
    #: Linear per-epoch warmup length applied to ``warmup_stages`` (0 = none).
    warmup_epochs: int = 0
    #: Stage IDs that receive warmup, e.g. ("mf", "mm"). Empty = no warmup.
    warmup_stages: tuple[str, ...] = ()
    #: Optional global L2 gradient-norm clip, applied after backward and before
    #: the optimizer step. ``None`` (default) is the historical behaviour and is
    #: omitted from the serialized configuration so existing identities are stable.
    grad_clip_norm: float | None = None

    def __post_init__(self) -> None:
        if self.type not in OPTIMIZER_TYPES:
            raise ValueError("optimizer.type must be 'adam'")
        if self.learning_rate <= 0:
            raise ValueError("optimizer.learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("optimizer.weight_decay must be non-negative")
        if self.grad_clip_norm is not None and not (
            math.isfinite(self.grad_clip_norm) and self.grad_clip_norm > 0
        ):
            raise ValueError("optimizer.grad_clip_norm must be a finite positive number or null")
        if self.alpha is not None and (self.type != "safe_rmsprop" or not 0 < self.alpha < 1):
            raise ValueError("optimizer.alpha applies only to safe_rmsprop and must be in (0,1)")
        if self.momentum is not None and (self.type != "safe_sgd" or not 0 <= self.momentum < 1):
            raise ValueError("optimizer.momentum applies only to safe_sgd and must be in [0,1)")
        if self.warmup_epochs < 0:
            raise ValueError("optimizer.warmup_epochs must be non-negative")
        if self.warmup_epochs == 0 and self.warmup_stages:
            raise ValueError("optimizer.warmup_stages requires warmup_epochs > 0")
        if self.warmup_epochs > 0 and not self.warmup_stages:
            raise ValueError("optimizer.warmup_epochs requires warmup_stages")


@dataclass(frozen=True)
class SchedulerConfig:
    step_size: int = 50
    gamma: float = 0.5
    step_mode: str = "before_epoch"

    def __post_init__(self) -> None:
        if self.step_size < 1:
            raise ValueError("training.scheduler.step_size must be >= 1")
        if self.gamma <= 0:
            raise ValueError("training.scheduler.gamma must be positive")
        if self.step_mode != "before_epoch":
            raise ValueError("training.scheduler.step_mode must be 'before_epoch'")


@dataclass(frozen=True)
class StageOptimizerConfig:
    type: str = "adam"
    learning_rate: float | None = None
    weight_decay: float | None = None
    scheduler: SchedulerConfig | None = None

    def __post_init__(self) -> None:
        if self.type not in OPTIMIZER_TYPES:
            raise ValueError("stage optimizer.type must be 'adam'")
        if self.learning_rate is not None and self.learning_rate <= 0:
            raise ValueError("stage optimizer.learning_rate must be positive if given")
        if self.weight_decay is not None and self.weight_decay < 0:
            raise ValueError("stage optimizer.weight_decay must be non-negative if given")


@dataclass(frozen=True)
class EncoderTrainabilityConfig:
    mode: str = "frozen"
    last_n: int = 0
    indices: tuple[int, ...] = ()
    lr_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in ENCODER_TRAINABILITY_MODES:
            raise ValueError(
                f"encoder mode must be 'frozen', 'all', 'last_n', or 'indices', got {self.mode!r}"
            )
        if self.mode == "last_n" and self.last_n < 1:
            raise ValueError("encoder.last_n must be >= 1 for mode=last_n")
        if self.mode != "last_n" and self.last_n != 0:
            raise ValueError("encoder.last_n is only valid for mode=last_n")
        if self.mode != "indices" and self.indices:
            raise ValueError("encoder.indices is only valid for mode=indices")
        if self.lr_scale < 0:
            raise ValueError("encoder.lr_scale must be non-negative")


@dataclass(frozen=True)
class BatchNormConfig:
    affine: str = "frozen"
    stats: str = "frozen"

    def __post_init__(self) -> None:
        if self.affine not in BATCH_NORM_MODES:
            raise ValueError(f"batch_norm.affine must be 'train' or 'frozen', got {self.affine!r}")
        if self.stats not in BATCH_NORM_MODES:
            raise ValueError(f"batch_norm.stats must be 'train' or 'frozen', got {self.stats!r}")


@dataclass(frozen=True)
class StageTrainableConfig:
    """Six independent six_step_v1 trainability groups."""

    context_encoder: bool = False
    rationale_encoder: bool = False
    instance_masker: bool = False
    prototype_masker: bool = False
    feature_selector: bool = False
    predictor: bool = False


@dataclass(frozen=True)
class StageLRScaleConfig:
    """Per-group learning-rate scales; every group defaults to 1.0."""

    context_encoder: float = 1.0
    rationale_encoder: float = 1.0
    instance_masker: float = 1.0
    prototype_masker: float = 1.0
    feature_selector: float = 1.0
    predictor: float = 1.0

    def __post_init__(self) -> None:
        for name in TRAINABLE_GROUPS:
            if getattr(self, name) < 0:
                raise ValueError(f"lr_scale.{name} must be non-negative")


@dataclass(frozen=True)
class CheckpointConfig:
    predictive_metric: str = "validation_balanced_accuracy"
    selection_metric: str = "validation_balanced_accuracy"
    predictive_mode: str = "max"
    selection_mode: str = "max"
    predictive_tolerance: float = 0.0

    def __post_init__(self) -> None:
        if self.predictive_mode not in CHECKPOINT_MODES:
            raise ValueError(
                f"checkpoint.predictive_mode must be 'min' or 'max', got {self.predictive_mode!r}"
            )
        if self.selection_mode not in CHECKPOINT_MODES:
            raise ValueError(
                f"checkpoint.selection_mode must be 'min' or 'max', got {self.selection_mode!r}"
            )
        if self.predictive_tolerance < 0:
            raise ValueError("checkpoint.predictive_tolerance must be non-negative")


@dataclass(frozen=True)
class StageConfig:
    """One training stage.

    F means that the role bypasses rationale selection; M means that it uses
    its structural mask and, when enabled, the shared feature selector.
    """

    stage_id: str
    instance_mask: str
    prototype_mask: str
    epochs: int
    trainable: StageTrainableConfig
    context_encoder: EncoderTrainabilityConfig
    rationale_encoder: EncoderTrainabilityConfig
    context_batch_norm: BatchNormConfig
    rationale_batch_norm: BatchNormConfig
    objective: LossConfig
    optimizer: StageOptimizerConfig
    checkpoint: CheckpointConfig
    lr_scale: StageLRScaleConfig = field(default_factory=StageLRScaleConfig)

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("stage.epochs must be >= 1")
        for name in ("instance_mask", "prototype_mask"):
            value = getattr(self, name)
            if value not in MASK_STATES:
                raise ValueError(f"stage.{name} must be 'full' or 'learned', got {value!r}")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 0
    epochs: int = 350
    batch_size: int = 32
    iterations_per_epoch: int = 50
    eval_batch_size: int = 64
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    device: str = "auto"
    stages: tuple[StageConfig, ...] = ()

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("training.epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("training.batch_size must be >= 1")
        if self.eval_batch_size < 1:
            raise ValueError("training.eval_batch_size must be >= 1")
        if self.iterations_per_epoch < 1:
            raise ValueError("training.iterations_per_epoch must be >= 1")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("training.device must be 'auto', 'cpu', or 'cuda'")


@dataclass(frozen=True)
class OutputsConfig:
    root: str = "runs/prototrim2/six_step_v1"


@dataclass(frozen=True)
class ReportingConfig:
    enabled: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("reporting.enabled must be boolean")


@dataclass(frozen=True)
class SpatialNicheSimulationConfig:
    """Parameters of the controlled spatial niche simulation (v0).

    One tissue section: a jittered lattice of points, a symmetric kNN graph,
    ``num_domains`` spatial domains, weak domain-marker genes, nuisance genes,
    and four clean sender/receiver genes (L_A, R_A, L_B, R_B).
    """

    seed: int = 0
    n_side: int = 40
    jitter: float = 0.35
    knn_k: int = 6
    num_domains: int = 3
    marker_genes_per_domain: int = 2
    marker_mu: float = 0.55
    nuisance_genes: int = 12
    expression_sigma: float = 1.0
    lr_high: float = 4.0
    lr_noise: float = 0.15
    mixed_patches: int = 8
    mixed_patch_radius_scale: float = 2.2
    islands: int = 24
    island_radius_scale: float = 1.35
    island_foreign_fraction: float = 0.25
    coherence_threshold: float = 0.75
    orientation_fraction: float = 0.25
    targets_per_domain_niche: int = 40

    def __post_init__(self) -> None:
        if self.n_side < 4:
            raise ValueError("simulation.n_side must be >= 4")
        if not 0.0 <= self.jitter < 0.5:
            raise ValueError("simulation.jitter must be in [0, 0.5)")
        if self.knn_k < 2:
            raise ValueError("simulation.knn_k must be >= 2")
        if self.num_domains < 2:
            raise ValueError("simulation.num_domains must be >= 2")
        if self.marker_genes_per_domain < 1:
            raise ValueError("simulation.marker_genes_per_domain must be >= 1")
        if self.marker_mu <= 0:
            raise ValueError("simulation.marker_mu must be positive")
        if self.nuisance_genes < 0:
            raise ValueError("simulation.nuisance_genes must be >= 0")
        if self.expression_sigma <= 0:
            raise ValueError("simulation.expression_sigma must be positive")
        if self.lr_high <= 0:
            raise ValueError("simulation.lr_high must be positive")
        if self.lr_noise < 0:
            raise ValueError("simulation.lr_noise must be >= 0")
        if self.mixed_patches < 0 or self.islands < 0:
            raise ValueError("simulation patch/island counts must be >= 0")
        if not 0.0 < self.island_foreign_fraction <= 1.0:
            raise ValueError("simulation.island_foreign_fraction must be in (0, 1]")
        if not 0.0 < self.coherence_threshold <= 1.0:
            raise ValueError("simulation.coherence_threshold must be in (0, 1]")
        if not 0.0 <= self.orientation_fraction <= 1.0:
            raise ValueError("simulation.orientation_fraction must be in [0, 1]")
        if self.targets_per_domain_niche < 1:
            raise ValueError("simulation.targets_per_domain_niche must be >= 1")


#: The canonical DIG/PGExplainer BA-2Motifs artifact.  Phase 3 LOADS this
#: pinned file rather than regenerating graphs at runtime: the generated
#: variant used random one-hot node features, which lifts message passing
#: above the 1-WL ceiling and lets a GIN saturate prediction by memorizing
#: per-graph tag fingerprints rather than by recovering the planted motif.
#: The canonical artifact uses CONSTANT 0.1 features, keeping BA-2Motifs the
#: pure-structure benchmark the motif-AUC target assumes.
BA2MOTIFS_ARTIFACT_PATH = "data/ba2motifs/BA_2Motifs.pkl"
BA2MOTIFS_ARTIFACT_SHA256 = "1bc52c4ea0bd650261f4a88d9906e091891827c1f0ed0663d84096285c95ad25"


@dataclass(frozen=True)
class BA2MotifsDatasetConfig:
    """Provenance of the pinned canonical BA-2Motifs artifact.

    There are no generation parameters: the dataset is a fixed file, not a
    runtime construction.  Both fields are required so the artifact identity
    always appears in the resolved config and always enters the experiment
    signature.
    """

    artifact_path: str
    artifact_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_path, str) or not self.artifact_path:
            raise ValueError("dataset.ba2motifs.artifact_path must be a non-empty path")
        digest = str(self.artifact_sha256).strip().lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(
                "dataset.ba2motifs.artifact_sha256 must be a 64-character hex digest, "
                f"got {self.artifact_sha256!r}"
            )
        object.__setattr__(self, "artifact_sha256", digest)


@dataclass(frozen=True)
class SpatialNicheV4SimulationConfig:
    """Tissue-level v4 simulation with validated distributed/convergent motifs.

    Four first-hop context programs (A-D) and four second-hop class programs
    (P-S).  Archetype A is a distributed partition; archetype B uses a shared
    hub whose pair identity is the class.  The v4 generator plants motifs on a
    hexagonal lattice, prevents target neighborhoods from overlapping, and
    samples negative-binomial counts once per physical spot.
    """

    seed: int = 1
    num_sections: int = 24
    n_side: int = 24
    spot_pitch_um: float = 100.0
    num_domains: int = 3
    targets_per_scenario: int = 4
    min_target_distance: int = 5
    packing_attempts: int = 40
    # gene model
    num_genes: int = 256
    program_genes_per_group: int = 24
    housekeeping_genes: int = 16
    program_log_fold_change: float = 2.8
    gene_abundance_log_sd: float = 0.25
    housekeeping_baseline_log_offset: float = 0.2
    background_baseline_log_offset: float = -0.4
    count_dispersion: float = 50.0
    dispersion_log_sd: float = 0.0
    library_size_median: int = 9720
    library_size_log_sd: float = 0.35
    normalization_target: float = 10000.0
    standardize_section_features: bool = True

    @property
    def background_genes(self) -> int:
        informative = 8 * self.program_genes_per_group + self.housekeeping_genes
        return self.num_genes - informative

    def __post_init__(self) -> None:
        if self.num_sections < 3:
            raise ValueError("simulation_v4.num_sections must be >= 3")
        if self.n_side < 8:
            raise ValueError("simulation_v4.n_side must be >= 8")
        if self.spot_pitch_um <= 0:
            raise ValueError("simulation_v4.spot_pitch_um must be positive")
        if self.num_domains != 3:
            raise ValueError("simulation_v4.num_domains must be 3")
        if self.targets_per_scenario < 1:
            raise ValueError("simulation_v4.targets_per_scenario must be >= 1")
        if self.min_target_distance < 3:
            raise ValueError("simulation_v4.min_target_distance must be >= 3")
        if self.packing_attempts < 1:
            raise ValueError("simulation_v4.packing_attempts must be >= 1")
        if self.program_genes_per_group < 1:
            raise ValueError("simulation_v4.program_genes_per_group must be >= 1")
        if self.housekeeping_genes < 0:
            raise ValueError("simulation_v4.housekeeping_genes must be >= 0")
        if self.background_genes < 1:
            raise ValueError("simulation_v4.num_genes is too small for the gene groups")
        if self.program_log_fold_change < 0:
            raise ValueError("simulation_v4.program_log_fold_change must be >= 0")
        if self.gene_abundance_log_sd < 0 or self.library_size_log_sd < 0:
            raise ValueError("simulation_v4 log-scale standard deviations must be >= 0")
        if self.dispersion_log_sd < 0:
            raise ValueError("simulation_v4.dispersion_log_sd must be >= 0")
        if self.count_dispersion <= 0:
            raise ValueError("simulation_v4.count_dispersion must be positive")
        if self.library_size_median < 1:
            raise ValueError("simulation_v4.library_size_median must be >= 1")
        if self.normalization_target <= 0:
            raise ValueError("simulation_v4.normalization_target must be positive")
        if not isinstance(self.standardize_section_features, bool):
            raise ValueError("simulation_v4.standardize_section_features must be boolean")


@dataclass(frozen=True)
class SpatialNicheV1SimulationConfig:
    """Conventional Visium-like spot counts with v0 spatial labels/witnesses."""

    seed: int = 1
    num_sections: int = 6
    n_side: int = 40
    spot_pitch_um: float = 100.0
    num_domains: int = 3
    mixed_patches: int = 8
    mixed_patch_radius_scale: float = 2.2
    islands: int = 24
    island_radius_scale: float = 1.35
    island_foreign_fraction: float = 0.25
    coherence_threshold: float = 0.75
    targets_per_domain_niche: int = 8
    neighbor_mixture_weight: float = 0.3
    spot_mixture_concentration: float = 40.0
    ambient_domain_fraction: float = 0.1
    num_genes: int = 5000
    marker_genes_per_domain: int = 12
    program_genes: int = 128
    program_count: int = 4
    program_smoothing_steps: int = 3
    program_loading_sd: float = 1.0
    housekeeping_genes: int = 64
    library_size_median: int = 9720
    library_size_log_sd: float = 0.35
    gene_abundance_log_sd: float = 0.7
    marker_log_fold_change: float = 0.1
    marker_baseline_log_offset: float = -0.3
    program_baseline_log_offset: float = -0.2
    housekeeping_baseline_log_offset: float = 0.8
    background_baseline_log_offset: float = -0.5
    program_log_effect_sd: float = 0.15
    section_batch_log_sd: float = 0.08
    count_dispersion: float = 50.0
    normalization_target: float = 10000.0

    @property
    def background_genes(self) -> int:
        return (
            self.num_genes
            - self.num_domains * self.marker_genes_per_domain
            - self.program_genes
            - self.housekeeping_genes
        )

    def __post_init__(self) -> None:
        if self.num_sections < 3:
            raise ValueError("simulation_v1.num_sections must be >= 3 for section holdout")
        if self.n_side < 8:
            raise ValueError("simulation_v1.n_side must be >= 8")
        if self.spot_pitch_um <= 0:
            raise ValueError("simulation_v1.spot_pitch_um must be positive")
        if self.num_domains < 2:
            raise ValueError("simulation_v1.num_domains must be >= 2")
        if self.mixed_patches < 0 or self.islands < 0:
            raise ValueError("simulation_v1 patch/island counts must be >= 0")
        if not 0.0 < self.island_foreign_fraction <= 1.0:
            raise ValueError("simulation_v1.island_foreign_fraction must be in (0, 1]")
        if not 0.0 < self.coherence_threshold <= 1.0:
            raise ValueError("simulation_v1.coherence_threshold must be in (0, 1]")
        if self.targets_per_domain_niche < 1:
            raise ValueError("simulation_v1.targets_per_domain_niche must be >= 1")
        if not 0.0 <= self.neighbor_mixture_weight < 1.0:
            raise ValueError("simulation_v1.neighbor_mixture_weight must be in [0, 1)")
        if self.spot_mixture_concentration <= 0:
            raise ValueError("simulation_v1.spot_mixture_concentration must be positive")
        if not 0.0 <= self.ambient_domain_fraction < 1.0:
            raise ValueError("simulation_v1.ambient_domain_fraction must be in [0, 1)")
        if self.marker_genes_per_domain < 1:
            raise ValueError("simulation_v1.marker_genes_per_domain must be >= 1")
        if self.program_genes < 0 or self.housekeeping_genes < 0:
            raise ValueError("simulation_v1 program/housekeeping gene counts must be >= 0")
        if self.program_genes == 0:
            if self.program_count != 0:
                raise ValueError("simulation_v1.program_count must be 0 when program_genes=0")
        elif not 1 <= self.program_count <= self.program_genes:
            raise ValueError("simulation_v1.program_count must be between 1 and program_genes")
        if self.program_smoothing_steps < 0:
            raise ValueError("simulation_v1.program_smoothing_steps must be >= 0")
        if self.program_loading_sd < 0:
            raise ValueError("simulation_v1.program_loading_sd must be >= 0")
        informative = (
            self.num_domains * self.marker_genes_per_domain
            + self.program_genes
            + self.housekeeping_genes
        )
        if self.num_genes <= informative:
            raise ValueError(
                "simulation_v1.num_genes must exceed domain-marker, program, and "
                "housekeeping feature counts"
            )
        if self.library_size_median < 1:
            raise ValueError("simulation_v1.library_size_median must be >= 1")
        if self.library_size_log_sd < 0 or self.gene_abundance_log_sd < 0:
            raise ValueError("simulation_v1 log-scale standard deviations must be >= 0")
        if self.marker_log_fold_change < 0:
            raise ValueError("simulation_v1.marker_log_fold_change must be >= 0")
        if self.program_log_effect_sd < 0 or self.section_batch_log_sd < 0:
            raise ValueError("simulation_v1 effect standard deviations must be >= 0")
        if self.count_dispersion <= 0:
            raise ValueError("simulation_v1.count_dispersion must be positive")
        if self.normalization_target <= 0:
            raise ValueError("simulation_v1.normalization_target must be positive")


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset identity and split generation.

    ``split_seed`` is the seed that GENERATES the train/validation/test split
    and is deliberately separate from ``training.seed``.  Holding the split
    fixed while varying the training seed is what a repeated-seed study
    requires; ``None`` falls back to ``training.seed`` so existing configs
    keep their current split.
    """

    name: str = "mutag"
    root: str = "data"
    ego_hops: int | None = None
    split_seed: int | None = None
    content_sha256: str | None = None
    simulation: SpatialNicheSimulationConfig | None = None
    ba2motifs: BA2MotifsDatasetConfig | None = None
    split_policy: str = "example_stratified"
    simulation_v4: SpatialNicheV4SimulationConfig | None = None

    def __post_init__(self) -> None:
        if self.name not in DATASET_NAMES:
            raise ValueError(f"dataset.name must be one of {DATASET_NAMES}, got {self.name!r}")
        if self.split_policy not in ("example_stratified", "section_heldout"):
            raise ValueError(
                "dataset.split_policy must be 'example_stratified' or 'section_heldout'"
            )
        if self.name == "spatial_niche_v4_clean":
            if self.simulation_v4 is None or self.ego_hops is None:
                raise ValueError("spatial_niche_v4_clean requires simulation_v4 and ego_hops")
            if self.split_policy != "section_heldout":
                raise ValueError("spatial_niche_v4_clean requires split_policy='section_heldout'")
        elif self.simulation_v4 is not None:
            raise ValueError("dataset.simulation_v4 is only valid for spatial_niche_v4_clean")
        elif self.split_policy == "section_heldout":
            raise ValueError("section_heldout split policy is supported only for spatial_niche_v4_clean")
        if self.simulation is not None and self.name != "spatial_niche_v0":
            raise ValueError(
                "dataset.simulation is only valid for dataset.name='spatial_niche_v0'"
            )
        if self.ba2motifs is not None and self.name != "ba2motifs":
            raise ValueError("dataset.ba2motifs is only valid for dataset.name='ba2motifs'")
        if self.name == "ba2motifs" and self.ba2motifs is None:
            raise ValueError(
                "dataset.ba2motifs artifact provenance (artifact_path, "
                "artifact_sha256) is required"
            )
        if self.name == "spatial_niche_v0" and self.simulation is None:
            raise ValueError("dataset.simulation is required for 'spatial_niche_v0'")
        if self.content_sha256 is not None:
            digest = str(self.content_sha256).strip().lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("dataset.content_sha256 must be a 64-character hex digest")
            if self.name != "mutag":
                raise ValueError("dataset.content_sha256 is currently supported only for MUTAG")
            object.__setattr__(self, "content_sha256", digest)
        if self.ego_hops is not None and self.ego_hops < 1:
            raise ValueError("dataset.ego_hops must be >= 1 when given")


@dataclass(frozen=True)
class RunConfig:
    """Which model family this run trains.

    ``prototrim`` is the canonical similarity-only prototype model.
    ``encoder_linear_control`` is the explicitly labelled capacity control: the
    same encoder with an ordinary linear classification head.  It is never
    reachable from the ProtoTRIM prediction path.
    """

    kind: str = "prototrim"
    purpose: str = "canonical_experiment"
    a0_diagnostics: bool = False

    def __post_init__(self) -> None:
        if self.kind not in RUN_KINDS:
            raise ValueError(f"run.kind must be one of {RUN_KINDS}, got {self.kind!r}")
        if self.purpose not in RUN_PURPOSES:
            raise ValueError(f"run.purpose must be one of {RUN_PURPOSES}, got {self.purpose!r}")
        if self.a0_diagnostics and self.kind != "prototrim":
            raise ValueError("run.a0_diagnostics is only valid for run.kind='prototrim'")


@dataclass(frozen=True)
class ProtoTRIM2Config:
    dataset: DatasetConfig
    model: ModelConfig
    optimizer: OptimizerConfig
    training: TrainingConfig
    schema_version: int = 3
    outputs: OutputsConfig = field(default_factory=OutputsConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def __post_init__(self) -> None:
        if self.schema_version != 3:
            raise ValueError("six_step_v1 requires config schema_version=3")
        for stage in self.training.stages:
            if stage.optimizer.type != self.optimizer.type:
                raise ValueError(
                    f"stage {stage.stage_id!r} sets optimizer.type={stage.optimizer.type!r}, "
                    f"which differs from the global optimizer.type={self.optimizer.type!r}; "
                    "stage-level optimizer type overrides are not supported (optimizer choice is global)"
                )
        task = self.model.task
        dataset_task = DATASET_TASKS[self.dataset.name]
        if dataset_task != task:
            raise ValueError(
                f"dataset {self.dataset.name!r} defines task {dataset_task!r} "
                f"but model.task is {task!r}"
            )
        if (
            self.run.a0_diagnostics
            and self.dataset.name == "mutag"
            and self.dataset.content_sha256 is None
        ):
            raise ValueError("A0 MUTAG configs must pin dataset.content_sha256 before training")
        if task == "node_classification":
            if self.dataset.ego_hops is None:
                raise ValueError("dataset.ego_hops is required for node classification")
            message_passing_depth = self.model.context_encoder.num_layers - 1
            if self.dataset.ego_hops != message_passing_depth:
                raise ValueError(
                    f"dataset.ego_hops must equal the message-passing depth "
                    f"model.context_encoder.num_layers - 1 = {message_passing_depth}, "
                    f"got {self.dataset.ego_hops}"
                )
            if self.dataset.name == "spatial_niche_v0" and self.dataset.ego_hops < 2:
                raise ValueError(
                    "spatial_niche_v0 defines niches over 2 hops, so "
                    "dataset.ego_hops must be at least 2 "
                    "(encoder.num_layers must be at least 3)"
                )
        elif self.dataset.ego_hops is not None:
            raise ValueError("dataset.ego_hops is only valid for node classification")
        selection = self.model.prototypes.selection
        if selection.strategy == "barycenter_diverse":
            if self.run.purpose != "compute_smoke":
                raise ValueError(
                    "barycenter_diverse is experimental and requires run.purpose='compute_smoke'"
                )
            if self.model.similarity.type not in ("node_ot", "fgw"):
                raise ValueError(
                    "barycenter_diverse is supported only with node_ot or fgw geometry"
                )
        self._validate_refresh_events()
        self._validate_feature_selection()
        self._validate_separation_geometry()

    def _validate_feature_selection(self) -> None:
        selection = self.model.feature_selection
        if not selection.enabled:
            if self.dataset.name in ("mutag", "ba2motifs"):
                return
            return
        if self.dataset.name not in ("spatial_niche_v0", "spatial_niche_v4_clean"):
            raise ValueError(
                "feature selection is enabled only for the rooted spatial niche tasks"
            )
        if not self.training.stages:
            raise ValueError("feature selection requires explicit training stages with an M role")
        if not any(
            stage.instance_mask == "learned" or stage.prototype_mask == "learned"
            for stage in self.training.stages
        ):
            raise ValueError(
                "feature selection is enabled but no stage executes rationale selection"
            )
        if not any(stage.trainable.feature_selector for stage in self.training.stages):
            raise ValueError(
                "feature selection is enabled but feature_selector is never trainable"
            )

    def _validate_separation_geometry(self) -> None:
        """A separation margin may not be silently reused across geometries."""
        geometry = self.model.similarity.type
        if geometry in SEPARATION_CALIBRATED_GEOMETRIES:
            return
        for stage in self.training.stages:
            terms = stage.objective.prototype_terms
            if terms is None or terms.separation is None:
                continue
            if terms.separation.weight is None:
                continue
            if terms.separation.margin_calibrated_for == geometry:
                continue
            raise ValueError(
                f"stage {stage.stage_id!r} enables prototype separation under "
                f"model.similarity.type={geometry!r}, for which no separation "
                "margin is calibrated. Separation defaults OFF outside "
                f"{SEPARATION_CALIBRATED_GEOMETRIES}. To proceed anyway, set "
                "prototype_terms.separation.margin_calibrated_for="
                f"{geometry!r} as an explicit acknowledgement."
            )

    def _validate_refresh_events(self) -> None:
        """Every refresh event must name a declared stage and a valid epoch (C13)."""
        events = self.model.prototypes.selection.refresh_at
        after_best = self.model.prototypes.selection.refresh_after_best
        if not events and not after_best:
            return
        stages = self.training.stages
        if not stages:
            # A Phase-1 config with no explicit stages resolves to a single FF
            # stage later; validate against that id.
            declared = {"ff": self.training.epochs}
        else:
            declared = {stage.stage_id: int(stage.epochs) for stage in stages}
        for event in events:
            if event.stage not in declared:
                raise ValueError(
                    f"refresh_at event names unknown stage {event.stage!r}; "
                    f"declared stages are {sorted(declared)}"
                )
            if event.epoch > declared[event.stage]:
                raise ValueError(
                    f"refresh_at event (stage={event.stage!r}, epoch={event.epoch}) "
                    f"exceeds that stage's epochs ({declared[event.stage]})"
                )
        for stage_id in after_best:
            if stage_id not in declared:
                raise ValueError(
                    f"refresh_after_best names unknown stage {stage_id!r}; "
                    f"declared stages are {sorted(declared)}"
                )


def _dict_to_dataclass(cls: type, value: Any) -> Any:
    if not isinstance(value, dict):
        raise ValueError(f"expected mapping for {cls.__name__}, got {type(value).__name__}")
    fields = {f.name for f in cls.__dataclass_fields__.values()}
    for key in value:
        if key not in fields:
            raise ValueError(f"unexpected field {key!r} for {cls.__name__}")
    type_hints = get_type_hints(cls)
    parsed: dict[str, Any] = {}
    for f in cls.__dataclass_fields__.values():
        if f.name in value:
            field_type = type_hints.get(f.name, f.type)
            # Unwrap Optional[T] -> T for dataclass detection.
            args = getattr(field_type, "__args__", ())
            unwrapped = field_type
            if type(None) in args:
                non_none = [a for a in args if a is not type(None)]
                if len(non_none) == 1:
                    unwrapped = non_none[0]
            if value[f.name] is None:
                parsed[f.name] = None
            elif hasattr(unwrapped, "__dataclass_fields__"):
                parsed[f.name] = _dict_to_dataclass(unwrapped, value[f.name])
            elif getattr(unwrapped, "__origin__", None) is tuple:
                tuple_args = getattr(unwrapped, "__args__", ())
                inner_type = tuple_args[0]
                if hasattr(inner_type, "__dataclass_fields__"):
                    parsed[f.name] = tuple(
                        _dict_to_dataclass(inner_type, item) for item in value[f.name]
                    )
                else:
                    parsed[f.name] = tuple(value[f.name])
            else:
                parsed[f.name] = value[f.name]
        elif f.default_factory is not MISSING:
            parsed[f.name] = f.default_factory()
        elif f.default is not MISSING:
            parsed[f.name] = f.default
        else:
            raise ValueError(f"missing required field {f.name!r} for {cls.__name__}")
    return cls(**parsed)


def load_config(path: str | Path) -> ProtoTRIM2Config:
    """Load and validate a Phase 2 YAML config."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return resolve_config(raw)


def resolve_config(raw: Any) -> ProtoTRIM2Config:
    """Resolve and validate a raw configuration mapping."""
    if not isinstance(raw, dict):
        raise ValueError("config must be a YAML mapping")
    if raw.get("schema_version") != 3:
        raise ValueError(
            "six_step_v1 requires explicit schema_version: 3; old ProtoTRIM2 "
            "configs must be migrated explicitly and are not reinterpreted"
        )
    model_raw = raw.get("model", {})
    if not isinstance(model_raw, dict) or model_raw.get("semantics_version") != "six_step_v1":
        raise ValueError("model.semantics_version must explicitly be 'six_step_v1'")
    if "encoder" in model_raw:
        raise ValueError(
            "model.encoder is a legacy shared encoder; specify context_encoder and "
            "rationale_encoder explicitly"
        )
    for encoder_name in ("context_encoder", "rationale_encoder"):
        encoder_raw = model_raw.get(encoder_name, {})
        if isinstance(encoder_raw, dict) and "pooling" in encoder_raw:
            raise ValueError(
                f"model.{encoder_name}.pooling is obsolete; readouts belong to the "
                "configured comparison geometry"
            )
    masking_raw = model_raw.get("masking", {})
    if isinstance(masking_raw, dict):
        for key in ("structural_context", "cross_twin_context", "feature"):
            if key in masking_raw:
                raise ValueError(
                    f"model.masking.{key} is legacy semantics and is not supported by six_step_v1"
                )
    training_raw = raw.get("training", {})
    stage_rows = training_raw.get("stages", ()) if isinstance(training_raw, dict) else ()
    for stage in stage_rows or ():
        if not isinstance(stage, dict):
            continue
        legacy_fields = {
            "encoder",
            "batch_norm",
            "instance_feature_mask",
            "prototype_feature_mask",
        } & set(stage)
        if legacy_fields:
            raise ValueError(
                "legacy stage fields are not supported by six_step_v1: "
                f"{sorted(legacy_fields)}; use context_encoder, rationale_encoder, "
                "separate batch-norm fields, and model.feature_selection"
            )
        trainable = stage.get("trainable", {})
        if isinstance(trainable, dict):
            old_trainability = {
                "encoder",
                "instance_feature_masker",
                "prototype_feature_masker",
            } & set(trainable)
            if old_trainability:
                raise ValueError(
                    "legacy trainable groups are not supported by six_step_v1: "
                    f"{sorted(old_trainability)}"
                )
    config = _dict_to_dataclass(ProtoTRIM2Config, raw)
    if not config.training.stages:
        config = _default_single_stage(config)
    return config


def _default_single_stage(config: ProtoTRIM2Config) -> ProtoTRIM2Config:
    """Provide a backward-compatible single FF stage for Phase 1 configs."""
    from dataclasses import replace

    ff_stage = StageConfig(
        stage_id="ff",
        instance_mask="full",
        prototype_mask="full",
        epochs=config.training.epochs,
        trainable=StageTrainableConfig(context_encoder=True, predictor=True),
        context_encoder=EncoderTrainabilityConfig(mode="all", lr_scale=1.0),
        rationale_encoder=EncoderTrainabilityConfig(mode="frozen", lr_scale=0.0),
        context_batch_norm=BatchNormConfig(affine="train", stats="train"),
        rationale_batch_norm=BatchNormConfig(affine="frozen", stats="frozen"),
        objective=LossConfig(ce_weight=1.0),
        optimizer=StageOptimizerConfig(
            type=config.optimizer.type,
            learning_rate=config.optimizer.learning_rate,
            weight_decay=config.optimizer.weight_decay,
            scheduler=config.training.scheduler,
        ),
        checkpoint=CheckpointConfig(
            predictive_metric="validation_balanced_accuracy",
            selection_metric="validation_balanced_accuracy",
            predictive_mode="max",
            selection_mode="max",
            predictive_tolerance=0.0,
        ),
    )
    return replace(config, training=replace(config.training, stages=(ff_stage,)))


def config_to_dict(config: ProtoTRIM2Config) -> dict[str, Any]:
    """Serialize a resolved config to a plain dict for YAML/JSON output."""
    from dataclasses import asdict

    payload = asdict(config)
    # Omit the spatial v4 clean fields when absent so existing identities are unchanged.
    if payload["dataset"].get("simulation_v4") is None:
        payload["dataset"].pop("simulation_v4", None)
    if payload["dataset"].get("split_policy") == "example_stratified":
        payload["dataset"].pop("split_policy", None)
    # Keep existing non-BA resolved configs and their scientific signatures
    # byte-for-byte stable as this adapter is added.
    if payload["dataset"].get("ba2motifs") is None:
        payload["dataset"].pop("ba2motifs", None)
    if payload["dataset"].get("content_sha256") is None:
        payload["dataset"].pop("content_sha256", None)
    # Omit unset/default optional optimizer fields so historical identities are unchanged.
    for key in ("grad_clip_norm", "alpha", "momentum"):
        if payload["optimizer"].get(key) is None:
            payload["optimizer"].pop(key, None)
    no_warmup = not payload["optimizer"].get("warmup_stages")
    if no_warmup and payload["optimizer"].get("warmup_epochs") == 0:
        payload["optimizer"].pop("warmup_epochs", None)
        payload["optimizer"].pop("warmup_stages", None)
    return payload
