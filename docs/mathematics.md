# Mathematics of ProtoTRIM2

This guide maps the ProtoTRIM2 mathematics to the current implementation. The
source of truth is `src/prototrim2/model/`, not historical notes. The central
entry point is `ProtoTRIM2.forward_detailed` in
[`src/prototrim2/model/core.py`](../src/prototrim2/model/core.py); it runs the
six steps in order and is documented step by step in its docstring.

## Notation

- `G = (V, A, X)` is a graph with nodes `V`, **directed arcs** `A`
  (PyG `edge_index`, both directions of every bond), and node features `X`.
- `e` indexes a **unique undirected edge**; both arcs of a bond share one
  rationale variable (`uid` in `model/masking.py`).
- `C` classes, `K` prototypes per class, `B` examples per batch.
- `h_v` is a node embedding, `m_v` a node mass/participation, `z` a pooled
  readout.
- `E_F` is the context encoder, `E_R` the rationale encoder, `M_role` the
  role-specific structural masker.

---

## 1. Prototype parent selection

**Purpose.** Choose the real training examples that serve as prototype
parents `P_ck` (class `c`, slot `k`). This happens **outside ordinary forward
propagation**: initialization before training and refresh at explicit events.

**Equations.** Let `S_c` be the training examples of class `c`, and
`d(i, j)` the selection-geometry distance between full-context readouts.

Initialization is seeded, class-matched sampling without replacement:

```
P_ck ~ Uniform(S_c \ {P_c1, ..., P_c,k-1}),   k = 1..K
```

Refresh replaces each class's parents with a k-medoids solution:

```
M_c* = argmin_{M_c subset S_c, |M_c| = K}  sum_{i in S_c} min_{P in M_c} d(i, P)
```

solved with PAM BUILD/SWAP (`pam_build_swap`). Refresh events are discrete
`(stage_id, epoch)` pairs (`refresh_at`) or "after the best checkpoint of a
stage" (`refresh_after_best`).

**Inputs/outputs.** Input: `GraphCandidate`s, `k_per_class`, strategy and event
list. Output: a `PrototypeBank` of slots with `parent_graph_id`, `class_index`,
`slot_index`, plus an auditable refresh history.

**Implementation.** `PrototypeSelector.initialize/refresh/refresh_after_best`,
`select_fixed_random`, `select_kmedoids`, `select_kmedoids_bank`
(`src/prototrim2/model/selection.py`); `build_parent_distance_matrix`
(`src/prototrim2/model/selection_geometry.py`); bank drive and self-match
preparation in `initialize_prototypes`, `maybe_refresh_prototypes`,
`refresh_prototypes_after_best_stage`, `_prepare_self_match`
(`src/prototrim2/model/core.py`).

**Configuration.** `model.prototypes.k_per_class`, `self_match`,
`selection.strategy` (`random`/`encoded`/`updated`), `selection.seed`,
`selection.refresh_at`, `selection.refresh_after_best`.

**Tests.** `tests/test_selection.py`, `tests/test_selection_geometry.py`.

---

## 2. Context encoding

**Purpose.** Compute full-context representations `H^F = E_F(G)` for the input
instances and for the prototype parents.

**Equations.** With `h_v^(0) = x_v`, each GIN layer is

```
m_{u->v} = a_uv * h_u^(l)
h_v^(l+1) = Block( h_v^(l) + sum_{u->v} m_{u->v} )
```

where `a_uv` is an optional edge gate (absent in the context pass) and
`Block = Linear -> BatchNorm -> ReLU -> Linear -> BatchNorm -> ReLU`.
For GINE, messages are edge-conditioned:

```
m_{u->v} = ReLU( h_u^(l) + W_e e_uv )
```

Optional structural features `S(G) in R^{N x 3}` (normalized degree,
clustering, core number) are projected by a learned linear map and added to the
input features. Node tasks append a root indicator channel.

**Inputs/outputs.** Input: a PyG `Batch`. Output: `NodeEncoding` with dense
`node_embeddings [G, N, D]` and `node_validity [G, N]`.

**Implementation.** `ContextEncoder`, `CanonicalGINEncoder`,
`CanonicalGINEEncoder`, `CanonicalUpdateBlock`, `RationaleBatchNorm1d`,
`NodeEncoding`, `build_encoder` (`src/prototrim2/model/encoder.py`);
`ProtoTRIM2._context_pass`, `_prepare_context`, `_join_batches`,
`_split_encoding` (`src/prototrim2/model/core.py`); structural/root features
in `src/prototrim2/model/features.py`.

**Configuration.** `model.context_encoder` (and the derived
`rationale_encoder`), `model.structural_features`.

**Tests.** `tests/test_encoder.py`.

---

## 3. Twin rationale masking

**Purpose.** Score edges and build the instance and prototype rationale masks
according to the active state (`full`/`learned`) and the training/evaluation
mode.

**Equations.** For a unique undirected edge `e = (u, v)`:

```
r_e = [ h_u + h_v , |h_u - h_v| ]
l_e = M_role(r_e)
p_e = sigmoid(l_e)
```

During training, Binary-Concrete sampling with logistic noise `eps_e` and
temperature `tau`:

```
y_e = sigmoid((l_e + eps_e) / tau)
b_e = 1[y_e > 0.5]
b_e^ST = b_e + y_e - stopgrad(y_e)
```

During evaluation, a mass-matched top-k selection:

```
k = round(sum_e p_e)
b_e = 1[e among the k highest p_e]
```

subject to a task minimum (`0` for node tasks, `1` for graph tasks) and the
valid-edge count, with an empty-graph fallback for graph tasks. Node
participation is

```
c_v = 1[exists kept incident edge]              (hard)
q_v = 1 - prod_{e incident to v} (1 - y_e)      (soft)
m_v = c_v + q_v - stopgrad(q_v)                 (straight-through)
```

with the target node anchored to `m = 1` for node tasks. `M_instance` and
`M_prototype` have independent parameters.

**Inputs/outputs.** Input: encoded node embeddings + edge topology. Output per
role: logits, probabilities `p`, samples `y`, hard mask `b`, straight-through
mask `b_ST`, validity, topology, node participation, fallback counts, feature
gates and anchor diagnostics.

**Implementation.** `EdgeMasker`, `edge_representations`,
`gumbel_sigmoid_sample`, `logistic_noise`, `mass_matched_topk_mask`,
`empty_graph_fallback`, `endpoint_membership`, `role_node_mass`,
`target_anchor_diagnostics`, `build_batch_topology`, `EdgeTopologyCache`
(`src/prototrim2/model/masking.py`); `ProtoTRIM2._mask_rationales`,
`_score_mask`, `_node_participation` (`src/prototrim2/model/core.py`).

**Configuration.** `model.masking.structural.{hidden_dim, init_retention, tau}`;
per-stage `instance_mask`, `prototype_mask`.

**Tests.** `tests/test_masking.py`, `tests/test_model_six_step.py`.

---

## 4. Rationale re-encoding

**Purpose.** Construct the selected rationale and encode it with the shared
rationale encoder `E_R`.

**Equations.**

```
R_I    = Mask_I(G)          R_P,ck = Mask_P(P_ck)
H_I^R  = E_R(R_I)           H_P,ck^R = E_R(R_P,ck)
```

During training the original topology is kept, arc gates are the
straight-through edge values (`a_uv = b_e^ST`), node participation is supplied,
and relaxed feature gates are applied. During evaluation the literal retained
subgraph is extracted and relabelled, deterministic feature gates are applied,
and no edge gates are used. `E_R` is shared by both roles and is distinct from
`E_F`.

**Inputs/outputs.** Input: original batch, context encoding, mask output.
Output: rationale encoding, rationale batch, node membership and optional
structure cost. These become `ComparisonView`s carrying `node_embeddings`,
`node_validity`, `node_mass`, `root_index` and `structure`.

**Implementation.** `ProtoTRIM2._reencode_rationales`, `_encode_masked_role`,
`_view`, `_full_structure`, `_rationale_structure`,
`_flatten_node_membership` (`src/prototrim2/model/core.py`); literal
subgraph construction `build_rationale_batch`, `arc_gates_from_undirected`
(`src/prototrim2/model/masking.py`); feature gate preparation
`src/prototrim2/model/features.py`.

**Configuration.** `model.feature_selection.*`; stage mask states.

**Tests.** `tests/test_model_six_step.py`, `tests/test_feature_selection.py`.

---

## 5. Similarity computation

**Purpose.** Compare each instance rationale with every prototype rationale.

**Equations.** Task readout:

```
z_i  = sum_v m_iv h_iv^R         (graph classification)
z_ck = sum_u m_cku h_cku^R
z_i  = h_{i,root}^R              (node classification)
```

Implemented geometries:

```
cosine:       s_ick = cos(z_i, z_ck),      d_ick = 1 - s_ick
sqeuclidean:  d_ick = ||z_i - z_ck||^2,    s_ick = -d_ick
```

Outputs are `[B, C, K]` in class-major slot order. `node_ot` and `fgw` are
declared in the schema but have no implemented solver, so configuration rejects
them.

**Implementation.** `task_readout`, `cosine_similarity`, `CosineSimilarity`,
`SquaredEuclideanSimilarity`, `reshape_pairs`, `SimilarityResult`,
`ComparisonView`, `Similarity` (`src/prototrim2/model/similarity.py`);
`build_similarity`; step 5 of `forward_detailed`.

**Configuration.** `model.similarity.type`.

**Tests.** `tests/similarity/test_base.py`, `tests/similarity/test_embedding.py`.

---

## 6. Aggregation and prediction

**Purpose.** Convert prototype similarities into class scores, probabilities
and predicted labels.

**Equations.** With self-match exclusion applied during training:

```
mean:         S_ic = (1 / |K_ic|) sum_{k in K_ic} s_ick
nonnegative:  S_ic = beta_c + sum_k softplus(alpha_ck) s_ick
normalized:   S_ic = beta_c + sum_k softmax_k(alpha_c) s_ick
p_i = softmax(S_i),   yhat_i = argmax_c p_ic
```

`K_ic` is the participating slot set. Excluded slots contribute zero; an
all-excluded class contributes only its bias. `nonnegative` initializes
`softplus(alpha) = 1/K` and zero bias; `normalized` renormalizes the softmax
over participating slots.

**Implementation.** `MeanAggregator`, `LearnedNonnegativeLinearPredictor`,
`NormalizedWeightAggregator`, `build_aggregator`, `PredictionOutput`
(`src/prototrim2/model/aggregation.py`); self-match mask
`ProtoTRIM2.self_match_exclusion`, `_prepare_self_match`
(`src/prototrim2/model/core.py`); step 6 of `forward_detailed`.

**Configuration.** `model.aggregation.type`, `model.prototypes.self_match`.

**Tests.** `tests/test_prediction.py`.

---

## Training objective

The composed objective is

```
L = w_CE * L_CE
  + L_ret^I + L_ret^P
  + L_feat
  + L_clst + L_sep + L_div
```

Each term is independently enabled and may carry an epoch schedule; a disabled
term is not constructed.

```
L_CE   = -(1/N) sum_i log p_{i, y_i}

L_ret  = mean_g ( sum_e p_e v_e / sum_e v_e )                 (probability_mass)
       = mean_g (1/|E_g|) sum_e [ p log(p/r) + (1-p) log((1-p)/(1-r)) ]   (bernoulli_kl)

L_feat = lambda_reg * ( w_I * (1/F) sum_f E[gate^I_f]
                      + w_P * (1/F) sum_f E[gate^P_f] )

L_clst = (1/N) sum_i min_k d[i, y_i, k]
L_sep  = (1/N) sum_i [ m_sep - min_{c != y_i, k} d[i, c, k] ]_+
L_div  = sum_c sum_{k<l} ReLU( cos(z_ck, z_cl) - s_max )
```

Stage-dependent activation comes from the stage `objective`:
`instance`/`prototype` retention is only active when that role's mask is
learned, feature regularization only when feature selection is enabled, and
prototype terms only when configured with a nonzero scheduled weight.

**Implementation.** Composition: `compute_objective`, `ObjectiveResult`
([`src/prototrim2/model/objective.py`](../src/prototrim2/model/objective.py)).
Primitives: `evaluate_schedule`, `probability_mass_loss`, `bernoulli_kl_loss`,
`build_role_loss`, `clustering_loss`, `nearest_wrong_class_distance`,
`separation_loss`, `separation_within_margin_fraction`, `diversity_loss`
([`src/prototrim2/model/losses.py`](../src/prototrim2/model/losses.py)).
`training/trainer.py` only optimizes: it calls `compute_objective`, backpropagates
the total and steps the optimizer.

**Tests.** `tests/test_losses.py`, `tests/test_prototype_losses.py`,
`tests/test_trainer_objective.py`.

---

## Code and test correspondence

| Mathematical operation | Implementation | Tests |
|---|---|---|
| Prototype selection | `model/selection.py`, `model/selection_geometry.py` | `tests/test_selection.py`, `tests/test_selection_geometry.py` |
| Context encoding | `model/encoder.py`, `model/core.py::_context_pass` | `tests/test_encoder.py` |
| Twin masking | `model/masking.py`, `model/core.py::_mask_rationales` | `tests/test_masking.py`, `tests/test_model_six_step.py` |
| Rationale encoding | `model/core.py::_reencode_rationales`, `_encode_masked_role` | `tests/test_model_six_step.py`, `tests/test_feature_selection.py` |
| Similarity | `model/similarity.py` | `tests/similarity/test_base.py`, `tests/similarity/test_embedding.py` |
| Aggregation | `model/aggregation.py` | `tests/test_prediction.py` |
| Training objectives | `model/objective.py`, `model/losses.py` | `tests/test_losses.py`, `tests/test_prototype_losses.py`, `tests/test_trainer_objective.py` |
| End-to-end | `cli.py` -> `runner.py` | `tests/test_cli_end_to_end_smoke.py`, `tests/test_spatial_smoke.py` |

## Developer extension example: adding a loss term

1. **Loss implementation** -- add a pure function to
   `src/prototrim2/model/losses.py` (or reuse an existing one), e.g.
   `def margin_penalty(distance, labels, margin): ...`.
2. **Objective composition** -- in `src/prototrim2/model/objective.py`,
   `compute_objective` already receives the effective stage objective mapping.
   Add a block that reads its coefficient/schedule and accumulates the term
   (and its diagnostics), e.g.
   `if terms.margin is not None: add("margin_loss", weight * margin_penalty(...))`.
3. **Configuration** -- add the field to the relevant dataclass in
   `src/prototrim2/config.py` (`PrototypeTermsConfig` or `LossConfig`) with a
   default that leaves it disabled. If it is stage-scoped, include it in
   `StageSpec.from_config` (`src/prototrim2/training/stages.py`).
4. **Focused tests** -- add a mathematical case to
   `tests/test_prototype_losses.py`/`tests/test_losses.py` and, if it affects
   the total, one case in `tests/test_trainer_objective.py`.

The trainer loop does not need to change: it consumes `ObjectiveResult.total`
and the named diagnostics.

## Forward versus out-of-forward operations

Steps 2-6 and the objective are ordinary forward/backward computation. The
prototype bank (step 1) is initialized before training and refreshed only at
explicit events or after a best checkpoint, so it is not part of an ordinary
forward pass.
