# Configuration guide

ProtoTRIM2 is configured with a YAML file passed to the CLI:

```bash
uv run prototrim2 run --config configs/mutag.yaml
```

The schema is defined by the frozen dataclasses in
[`src/prototrim2/config.py`](../src/prototrim2/config.py). Unknown fields are
rejected, and every value is validated when the configuration is loaded. The
maintained examples are [`configs/ba2motifs.yaml`](../configs/ba2motifs.yaml),
[`configs/mutag.yaml`](../configs/mutag.yaml) and
[`configs/spatial.yaml`](../configs/spatial.yaml); a fast spatial validation
configuration is [`configs/spatial_smoke.yaml`](../configs/spatial_smoke.yaml).

The **fully resolved** configuration (every default materialized) is saved as
`config.yaml` inside each run directory.

## Resolution rules

1. `schema_version: 3` and `model.semantics_version: six_step_v1` must be given
   explicitly.
2. Omitted fields take their dataclass default. An explicit YAML `null` is kept
   as `None`; it is never replaced by a default.
3. Nested mappings may be partial: `trainable: {predictor: true}` leaves the
   other groups at their defaults.
4. `model.rationale_encoder` may be omitted; it is then expanded from
   `model.context_encoder` (the two must agree on every architectural field).
5. A stage without a `checkpoint` block inherits `training.checkpoint`. A stage
   `checkpoint` block is a **complete override**, not a field-wise merge.
6. Stage optimizer `learning_rate`/`weight_decay` fall back to the global
   optimizer; the optimizer *type* is always global.

## 1. Dataset and task

| Option | Default | Notes |
|---|---|---|
| `dataset.name` | `mutag` | `mutag`, `ba2motifs`, `spatial_niche_v0`, `spatial_niche_v4_clean`, `custom` |
| `dataset.root` | `data` | Root for benchmark data |
| `model.task` | required | `graph_classification` or `node_classification`; must match the dataset |
| `dataset.ego_hops` | `null` | Required for node tasks and must equal `context_encoder.num_layers - 1` |
| `dataset.split_seed` | `null` | Seed that generates the split; `null` falls back to `training.seed` |
| `dataset.split_policy` | `example_stratified` | `section_heldout` is only valid for `spatial_niche_v4_clean` |
| `dataset.content_sha256` | `null` | Optional MUTAG content pin (required when A0 diagnostics are on) |
| `dataset.simulation` | `null` | `spatial_niche_v0` generator parameters only |
| `dataset.simulation_v4` | `null` | `spatial_niche_v4_clean` generator parameters only |
| `dataset.ba2motifs` | `null` | `artifact_path` + `artifact_sha256`; required for `ba2motifs` |
| `dataset.custom` | `null` | `artifact_path` (+ optional `artifact_sha256`); required for `custom` |

See [data.md](data.md) for preparing each dataset.

## 2. Graph encoders

```yaml
model:
  context_encoder:
    type: gin          # gin | gine
    hidden_dim: 64
    num_layers: 5
  # rationale_encoder: optional; expanded from context_encoder when omitted
```

- `type`, `hidden_dim`, `num_layers` are the real choices.
- `num_mlp_layers` is fixed to `2` and `trainable_eps` to `false`.
- `edge_dim` is required for `gine` and forbidden for `gin`.
- The context encoder `E_F` and rationale encoder `E_R` share the architecture
  but have independent parameters. Only `rationale_encoder.initialization`
  (`from_context_at_first_masked_stage`) is role-specific.

Change these to trade capacity for runtime or when node features carry edge
attributes (`gine`).

## 3. Prototype selection and refresh

```yaml
model:
  prototypes:
    k_per_class: 4
    self_match: excluded_at_train
    selection:
      strategy: encoded          # random | encoded | updated
      seed: 0
      refresh_at: []             # [{stage: mf, epoch: 1}]
      refresh_after_best: [ff]
```

- Initial parents are always seeded-random, class-matched training examples.
- `random`: no refresh events. `encoded`: exactly one refresh event.
  `updated`: at least one refresh event.
- `refresh_at` events are discrete `(stage, epoch)` pairs; `refresh_after_best`
  refreshes from the best checkpoint of the named stage before the next stage.
- `geometry` (`comparison`), `algorithm` (`pam_build_swap`) and
  `symmetry_atol` are fixed/advanced.
- `k_per_class` must not exceed the number of training examples of any class.

Change `k_per_class`/`strategy` to study prototype specialization.

## 4. Structural rationale masking

```yaml
model:
  masking:
    structural:
      hidden_dim: 64
      init_retention: 0.9
      tau: 1.0
```

Controls the edge masker: its MLP width, initial retained-edge probability and
the Binary-Concrete temperature. The mask is active per stage through
`instance_mask`/`prototype_mask` (`full` or `learned`).

## 5. Feature/gene selection

```yaml
model:
  feature_selection:
    enabled: true
    regularization_weight: 0.1
    instance_weight: 0.5
    prototype_weight: 0.5
```

Only valid for `node_classification`. `regularization_weight` scales the
expected-L0 penalty; the role weights split it between instance and prototype.
`initialization_retention`, `beta`, `gamma` and `zeta` control the
Hard-Concrete distribution. `method`, `scope`, `conditioning`, `apply_to`,
`shared_across_roles`, `hidden_dim` and `deterministic_rule` are fixed
implementation constants and normally omitted.

## 6. Similarity and aggregation

```yaml
model:
  similarity: {type: cosine}       # cosine | sqeuclidean
  aggregation: {type: nonnegative} # mean | nonnegative | normalized
```

Implemented similarity geometries are `cosine` (`s = cos(z_i, z_p)`,
`d = 1 - s`) and `sqeuclidean` (`d = ||z_i - z_p||^2`, `s = -d`).
`node_ot` and `fgw` are declared in the schema for future development but are
**not implemented**: configuration validation rejects them.

Aggregation turns `[B, C, K]` similarities into `[B, C]` class scores:
`mean`, learned `nonnegative` weights (`softplus`), or `normalized` weights
(`softmax` over slots).

## 7. Training stages

```yaml
training:
  seed: 0
  batch_size: 32
  iterations_per_epoch: 50
  eval_batch_size: 64
  device: auto
  checkpoint: {selection_metric: validation_ce, selection_mode: min}
  stages:
    - stage_id: ff
      instance_mask: full
      prototype_mask: full
      epochs: 100
```

Stage fields: `stage_id`, `instance_mask`, `prototype_mask`, `epochs` are
required; everything else has a default (`trainable`, both encoder
trainability blocks, both batch-norm blocks, `objective`, `optimizer`,
`checkpoint`, `lr_scale`).

Standard masking states:

| State | `instance_mask` | `prototype_mask` | Meaning |
|---|---|---|---|
| FF | `full` | `full` | Both roles bypass rationale selection |
| MF | `learned` | `full` | Instance rationale only |
| FM | `full` | `learned` | Prototype rationale only |
| MM | `learned` | `learned` | Both rationales |

Trainability groups are `context_encoder`, `rationale_encoder`,
`instance_masker`, `prototype_masker`, `feature_selector`, `predictor`
(all default `false`). Encoder trainability uses `mode`
(`frozen`/`all`/`last_n`/`indices`), `last_n`, `indices`, `lr_scale`; batch norm
has independent `affine`/`stats` modes. `lr_scale` per group defaults to 1.0.

The checkpoint policy selects the epoch by predictive-quality band, then the
selection metric, then earliest epoch (`training/stages.py`).

## 8. Objective terms and coefficients

```yaml
training:
  stages:
    - stage_id: mf
      objective:
        ce_weight: 1.0
        instance:
          retention: {type: probability_mass, weight: {type: constant, value: 0.1}}
        prototype:
          retention: null
        prototype_terms:
          clustering: {weight: {type: constant, value: 0.1}}
          separation: {weight: {type: constant, value: 0.1}, margin: 0.5}
          diversity:  {weight: {type: constant, value: 0.05}, s_max: 0.8}
```

- `ce_weight`: classification term.
- `instance`/`prototype` retention: `probability_mass` or `bernoulli_kl`
  (the latter needs a `target` schedule). Weight schedules support
  `constant`, `linear` and `step`.
- `prototype_terms`: `clustering`, `separation`, `diversity`, each enabled by a
  weight schedule; `distance_source` is `prediction`.

Terms that are disabled or scheduled to zero are not constructed.

## 9. Reporting, outputs and run identity

```yaml
outputs: {root: runs}
reporting: {enabled: true}
run: {kind: prototrim, purpose: canonical_experiment, a0_diagnostics: true}
optimizer: {type: safe_adam, learning_rate: 0.01, weight_decay: 0.0}
```

- `outputs.root` is where `<dataset>/<run_id>/` is created.
- `reporting.enabled` writes figures and rationale bundles (not valid for the
  control run kind).
- `run.kind`: `prototrim` or `encoder_linear_control`; `run.purpose`:
  `canonical_experiment` or `compute_smoke`; `a0_diagnostics` adds the A0
  mask-health/stability artifacts (prototrim only; MUTAG then needs
  `dataset.content_sha256`).
- Optimizer: `type` (`adam`, `safe_adam`, `safe_rmsprop`, `safe_sgd`),
  `learning_rate`, `weight_decay`, `alpha` (RMSprop), `momentum` (SGD),
  `warmup_epochs` + `warmup_stages`, `grad_clip_norm`.

## Annotated example

```yaml
schema_version: 3
dataset:
  name: mutag                 # loader + task come from the dataset
model:
  task: graph_classification
  semantics_version: six_step_v1
  context_encoder: {type: gin, hidden_dim: 64, num_layers: 5}
                              # rationale_encoder is derived from this block
  prototypes:
    k_per_class: 4
    selection: {strategy: encoded, refresh_after_best: [ff]}
optimizer: {type: safe_adam, learning_rate: 0.01}

training:
  seed: 0
  checkpoint: {selection_metric: validation_ce, selection_mode: min}
  stages:                     # checkpoint policy inherited by every stage
    - stage_id: ff
      instance_mask: full
      prototype_mask: full
      epochs: 100
      trainable: {context_encoder: true, predictor: true}
      context_encoder: {mode: all}
      context_batch_norm: {affine: train, stats: train}
      optimizer: {learning_rate: 0.01, scheduler: {step_size: 50}}
    - stage_id: mf
      instance_mask: learned
      prototype_mask: full
      epochs: 100
      trainable: {rationale_encoder: true, instance_masker: true, predictor: true}
      rationale_encoder: {mode: all}
      rationale_batch_norm: {affine: train, stats: train}
      objective:
        instance:
          retention: {type: probability_mass, weight: {type: constant, value: 0.1}}
      optimizer: {learning_rate: 0.005, scheduler: {step_size: 50}}

outputs: {root: runs}
reporting: {enabled: true}
run: {a0_diagnostics: true}
```

More advanced controls (partial encoder unfreezing, `lr_scale`, warmup,
gradient clipping, prototype terms, stage-local checkpoint policies) are shown
in [`configs/advanced_stage_controls.yaml`](../configs/advanced_stage_controls.yaml).
