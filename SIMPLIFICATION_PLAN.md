# ProtoTRIM2 Repository Simplification — Planning and Architecture Audit

All findings below were produced read-only. No files were modified and no training was launched. Line numbers refer to the current checkout (`master`, HEAD `abd73d9`).

---

## 1. Executive assessment

### Measured baseline

| Metric | Count |
|---|---:|
| Python modules under `src/` | 62 (20,194 lines; 701 functions/methods; 108 classes by AST walk) |
| Test modules | 33 (5,438 lines; 238 test functions before parametrization) |
| Config dataclasses / declared fields | 43 / 253 |
| Resolved config leaves (MUTAG reference) | 218 from 134 raw YAML leaves |
| Reference experiments | 3 (BA-2Motifs, MUTAG, Clean Spatial v4) |
| Tracked files | 109 (references contain only the 3 `config.yaml`; `data/` and `runs/` are untracked) |

### What the architecture gets right

- The **six-step model is a real, traceable pipeline**: selection → context encoding → structural masking → rationale re-encoding → similarity → aggregation (`model_six_step.py:1332-1535`).
- **`records.py` is the canonical evaluation boundary**: `RunRecords` (records.py:117-157) serializes everything metrics/reporting need, and neither `metrics/` nor `reporting/` imports model internals (verified by grep).
- **Run directories are atomic and complete**: `outputs.ProtoTRIM2Run` writes a validated artifact contract (`outputs.py:86-103, 208-270`), the fully resolved config is saved (`runner.py:796`, `config.yaml` is mandatory), and identity is hashed (`identity.py:36-48`).
- **Numerical care is real**: float64 state-safe optimizers (`optim.py`), deterministic threads (`runner.py:514-545`), atomic `(theta, prototype-bank)` snapshots (`snapshot.py`), and explicit non-finite failure handling.

### Observed problems (with evidence)

1. **The CLI advertises six subcommand families whose modules do not exist.** `cli.py:39,55,63,75,92,189` lazily import `reporting.regenerate`, `reporting.audit`, `reporting.aggregate`, `diagnostics.rationale_logits`, `diagnostics.mutag_followup`, `sweep`. Only stale `.pyc` files remain in `__pycache__`; no sources exist and none were ever in git. Only `run`/`train` is fully functional.
2. **`model_six_step.py` (1,563 lines) contains a duplicated earlier generation of itself.** Eight methods are shadowed or unreferenced: `_view` (L795 shadowed by L1194), `_full_structure` (L814→L1220), `_rationale_structure` (L826→L1324), plus `_self_match_mask` L630, `_local_root_indices` L643, `_mask_role` L648, `_membership` L697, `_feature_output` L713, `_node_input` L730, `_literal_batch` L746, `_encode_rationale_role` L754. Verified at runtime by resolving `ProtoTRIM2._view.__code__.co_firstlineno == 1194`.
3. **Evaluation mathematics exists in at least two places.** `evaluation.py` (sklearn) and `metrics/` (numpy) compute accuracy/balanced accuracy from the same `RunRecords`; AUROC is called at 9 sites across 5 modules; mask-resolution statistics are implemented 3 times; prototype entropy/unused-slot/within-class similarity twice; NMI twice; `_role_records` 4 times.
4. **Configuration is much larger than experiments need.** 253 declared fields; 85 declared leaves are never set by any reference YAML; 53-65 leaves per YAML are set exactly to their defaults; `lr_scale` blocks are all 1.0; global optimizer LR/WD and `training.scheduler` are largely dead when stages exist; `spatial/config.yaml` has `training.epochs: 80` while its stages sum to 50.
5. **Several accepted config options are unreachable.** `node_ot`/`fgw` are fully validated (`config.py:262-362`) but `build_similarity` raises for them (`similarity/__init__.py:10-16`); `barycenter_diverse` is validated then rejected by `PrototypeSelector` (`selection.py:477-481`); `SpatialNicheV1SimulationConfig` (35 fields) has no `DatasetConfig` field; the full v4 generator in `simulation_v4.py` is not wired to a loader.
6. **A fresh clone cannot reproduce anything.** `data/`, `references/*` artifacts and `runs/` are all git-ignored; the README's `scripts/download_data.py` does not exist (and the README command `source .venv/bin/activate scripts/download_data.py` is malformed); reference configs hard-code `/repo/...` output roots. 20 of 33 test files depend on untracked `references/` artifacts.
7. **Tests are reconstruction-shaped.** Three near-identical `*_identity` files, three `*_inference` files, and many "Step N" tests exist; there is no `test_config.py` at all despite `config.py` being the largest module; `evaluation.py`, `control.py`, `snapshot.py`, `provenance.py`, and most of `reporting/` and `metrics/` have no direct tests.

### Architectural preferences (not observed problems)

- Whether the package should remain flat or be grouped into `model/`, `training/`, `data/`, `evaluation/` subpackages.
- Whether the OT/FGW geometry should be completed rather than removed.
- How many spatial simulators to support.
- Whether optional A0 diagnostics and reporting remain optional or become canonical.

---

## 2. Evidence-based inventory

### 2.1 Module inventory

Columns: `Usage` = CLI (reachable from `prototrim2 run`), OPT (optional CLI branch), TESTS/DEBUG, UNWIRED. Actions are preliminary.

#### Top-level package

| Module | Lines | Main responsibility | Dependencies | Usage | Preliminary action |
|---|---:|---|---|---|---|
| `cli.py` | 232 | Argparse entry; run/report/audit/aggregate/diagnose/sweep | config, runner (+6 missing modules) | CLI | Keep; trim to implemented commands |
| `config.py` | 1,591 | 43 frozen dataclasses, validation, YAML load, serialization | yaml | CLI | Keep, simplify |
| `runner.py` | 1,039 | Orchestration: data→split→model→train→evaluate→write→report→finalize | most of the package | CLI | Keep; remove dead `_evaluate` (254-265), `_diagnostic_summary` (993-1001) |
| `trainer.py` | 963 | Stage loop, objectives, optimizer, checkpoint selection, refresh events | losses, prototype_losses, optim, snapshot, stages, selection_geometry, a0 | CLI | Keep |
| `stages.py` | 220 | `StageSpec` resolution; checkpoint selection rule | config | CLI | Keep; simplify config surface |
| `model_six_step.py` | 1,563 | Six-step model | encoder, masking, selection, similarity, prediction, features | CLI | Keep; split + delete dead methods |
| `model.py` | 5 | Re-export `ProtoTRIM2` | model_six_step | CLI | Keep as public alias (or merge) |
| `encoder.py` | 348 | GIN/GINE message passing, rationale BN, context encoder | torch_geometric | CLI | Keep |
| `masking.py` | 651 | Edge topology, Concrete sampling, top-k determinization, membership, literal extraction, `EdgeMasker` | torch | CLI | Keep |
| `selection.py` | 685 | Prototype bank, random/PAM selection, refresh events | numpy; imported by datasets | CLI | Keep; delete `stable_seed` (unreferenced) |
| `selection_geometry.py` | 379 | Candidate distance matrices + content-addressed cache | similarity | CLI (refresh events) | Keep; remove unconnected `aligned_pair_distances` branch |
| `similarity/base.py` | 133 | `ComparisonView`, `SimilarityResult`, `Similarity` protocol | torch | CLI | Keep |
| `similarity/embedding.py` | 122 | Task readout, cosine, squared Euclidean | base | CLI | Keep |
| `similarity/__init__.py` | 16 | `build_similarity` factory | embedding | CLI | Keep (extend only when geometry exists) |
| `feature_selection.py` | 144 | Hard-Concrete feature gates | torch | OPT (node tasks) | Keep; remove unreferenced `parameters` property |
| `node_features.py` | 96 | Structural features, root indicator, batch preparation | encoder | CLI | Keep |
| `prediction.py` | 189 | Mean/nonnegative/normalized aggregators | torch | CLI | Keep |
| `losses.py` | 100 | Schedules, retention mass/KL | config | CLI | Keep |
| `prototype_losses.py` | 136 | Clustering, separation, diversity | torch | OPT | Keep; `pooled_embedding_distance` test-only |
| `optim.py` | 192 | Float64 state-safe Adam/RMSprop/SGD | torch | CLI | Keep |
| `snapshot.py` | 113 | Atomic `(theta, bank)` capture/restore | torch | CLI | Keep; `to_payload/from_payload` unreferenced |
| `identity.py` | 248 | `SplitSpec`, experiment signature | config dict | CLI | Keep |
| `provenance.py` | 80 | Source hash + environment manifest | git | CLI | Keep |
| `outputs.py` | 279 | Run directory contract, atomic writers | json | CLI | Keep; dead `write_reporting_manifest` |
| `records.py` | 660 | Canonical evaluation records + serialization | model outputs | CLI | Keep; move edge/truth helpers here for reuse |
| `evaluation.py` | 708 | Panels, prediction/rationale/prototype/faithfulness reports | own sklearn impls | CLI | Keep; merge metric math with `metrics/` |
| `a0_diagnostics.py` | 358 | Optional mask-health/stability accumulators | numpy, torch | OPT (`run.a0_diagnostics`) | Keep optional |
| `control.py` | 188 | Encoder+linear capacity control run kind | encoder, node_features | OPT (`encoder_linear_control`), untested | Investigate (keep or remove run kind) |
| `datasets.py` | 997 | Loaders for MUTAG, BA-2Motifs, spatial; bundles, splits helpers | simulation*, selection | CLI | Keep; split per dataset |
| `simulation.py` | 753 | Spatial niche v0 generator | simulation_visium | CLI (spatial_niche_v0) | Keep (supported dataset) or quarantine |
| `simulation_v4.py` | 778 | Full v4 generator | simulation_visium | PARTIAL: only helpers used by v4-clean | Investigate |
| `simulation_v4_clean.py` | 640 | Clean Spatial v4 generator | simulation_v4, simulation_visium | CLI | Keep |
| `simulation_visium.py` | 409 | Visium-like v1 generator | simulation | PARTIAL: only `_hex_spot_graph` (L149) used | Investigate (v1 config unwired) |

#### Subpackages

| Module | Lines | Main responsibility | Dependencies | Usage | Preliminary action |
|---|---:|---|---|---|---|
| `diagnostics/__init__.py` | 15 | Exports spatial | spatial | CLI | Keep |
| `diagnostics/spatial.py` | 264 | Spatial NMI/purity/specialization diagnostics | records, metrics.truth | CLI (spatial) | Keep; dedupe NMI |
| `diagnostics/spatial_v4_clean_witness.py` | 482 | Clean-witness diagnostics | records, dataset truth | CLI + reporting | Keep |
| `diagnostics/finite_trace.py` | 261 | Env-gated finite-value tracing (`PROTOTRIM2_FINITE_TRACE`) | torch | DEBUG (trainer) | Keep or move to dev tooling |
| `metrics/__init__.py` | 80 | Metric facade | all metrics modules | CLI | Keep |
| `metrics/base.py` | 90 | `MetricValue`, macro mean/std | numpy | CLI | Keep |
| `metrics/prediction.py` | 73 | Accuracy/balanced accuracy | base, records | CLI | Keep; merge with `evaluation.py` impl |
| `metrics/motif.py` | 111 | Motif AUROC/AUPRC | base | CLI | Keep |
| `metrics/retention.py` | 108 | Structural/feature retention | base | CLI | Keep |
| `metrics/prototypes.py` | 211 | Coverage, diversity, usage balance | base | CLI | Keep; absorb `evaluation.prototype_report` stats |
| `metrics/resolution.py` | 152 | Mask-resolution diagnostics | base | CLI | Merge with evaluation/A0 versions |
| `metrics/feature_selection.py` | 96 | Feature-mask diagnostics | base | CLI (node) | Keep |
| `metrics/macro_f1.py` | 105 | Macro-F1 audit | records | CLI (summary) | Keep |
| `metrics/truth.py` | 84 | Dataset capability predicates | records | CLI | Keep |
| `metrics/run.py` | 157 | `metrics.json` payload | all metrics | CLI | Keep |
| `reporting/__init__.py` | 0 | Marker | - | - | Keep |
| `reporting/run_reporting.py` | 172 | Reporting orchestration | export, figures, evidence, spatial, manifest | CLI (when enabled) | Keep |
| `reporting/export.py` | 565 | Example bundles, figures, slide, manifest | bundle, render, selection, coverage, spatial, palette | CLI | Keep |
| `reporting/bundle.py` | 262 | Bundle schema/validation/IO | records payload | CLI | Keep |
| `reporting/manifest.py` | 51 | Reporting manifest schema | - | CLI | Keep |
| `reporting/render.py` | 439 | Example figure rendering | bundle, palette | CLI | Keep |
| `reporting/baseline_figures.py` | 244 | Training/stage/prototype figures + macro-F1 audit | records, macro_f1 | CLI | Keep; `merge_run_figures` dead |
| `reporting/evidence.py` | 217 | Per-unit evidence/selection plan | records, witness | CLI | Keep |
| `reporting/evidence_figures.py` | 187 | GT overlay, gene selection, comparison | evidence, export | CLI | Keep; reuse evidence instead of recomputing |
| `reporting/coverage.py` | 124 | Coverage-grid example selection | records | CLI | Keep |
| `reporting/selection.py` | 88 | Best/worst/prototype selection | records | CLI | Keep |
| `reporting/spatial.py` | 231 | Slide table + overview figure | palette | CLI (spatial) | Keep |
| `reporting/summary.py` | 236 | `summary.json` assembly | records/metrics payloads | CLI (always) | Keep |
| `reporting/palette.py` | 74 | Shared colours | - | CLI | Keep |

Not inventoried above: `src/prototrim.egg-info/` is committed build metadata (tracked in git) and should leave version control; `Hy-Phren/` is an unrelated ignored dotfiles repo nested in the workspace.

### 2.2 Dependency analysis and the primary execution path

`prototrim2 run --config c.yaml`:

```
cli.main (cli.py:107) → cli._train (23) → config.load_config (config.py:1462)
  → runner.run_and_save (runner.py:776)
      → outputs.run_id (outputs.py:33)  [config + split + _code_fingerprint]
      → ProtoTRIM2Run.create/write_config (outputs.py:121-131)
      → runner.run_experiment (514) → _run_experiment_impl (300)
          → datasets.load_dataset (datasets.py:593) → _LOADERS (586) → per-dataset bundle
          → runner._resolve_split (169) → identity.SplitSpec (identity.py:60)
          → model.ProtoTRIM2 (model_six_step.py:74)
          → model.initialize_prototypes (223) [selection.py + selection_geometry.py]
          → trainer.ProtoTRIM2Trainer (trainer.py:378) → trainer.train (886)
              → _run_stage (659) → _train_batch (410) [losses.py, prototype_losses.py, optim.py]
              → stages.select_stage_epoch_with_status (stages.py:136)
              → snapshot.capture/restore (snapshot.py:74,97)
          → evaluation.evaluate_four_state_panel (evaluation.py:223)
          → records.collect_run_records (records.py:427)   [forward_detailed under no_grad]
          → evaluation.prediction_metrics / per_class_metrics
          → diagnostics.spatial / spatial_v4_clean_witness (dataset-gated, runner.py:285-297)
          → metrics.build_metrics_payload (metrics/run.py:86)
          → runner._final_diagnostics (606)
      → run.write_* (checkpoint, bank, history, evaluation, split, metrics, extras...)
      → reporting.run_reporting.write_run_reporting (run_reporting.py:51)  [if reporting.enabled]
      → run_manifest.json + summary.json (runner.py:920-987)
      → run.finalize (outputs.py:263)
```

Dynamic/configuration-dependent behavior: lazy imports in `cli.py`; `_LOADERS` registry (datasets.py:586-590, extended at 997); `run.kind == encoder_linear_control` branch (runner.py:338-349 → control.py); `reporting.enabled` and `run.a0_diagnostics` gates; dataset-name gate for spatial diagnostics (runner.py:295-296); PyG's own MUTAG download/processing; `PROTOTRIM2_FINITE_TRACE` env gate.

Modules reached only through the CLI path: all of the above. Modules reached only by tests or debug: none exclusively, but `control.py` has no tests, `diagnostics/finite_trace.py` is debug-only, and `simulation_v4.py` / most of `simulation_visium.py` are not reachable from any loader.

### 2.3 Mathematical architecture audit

| Component | Implementation (main symbols) | Contract | Config | Related losses | Tests | Infrastructure dependencies |
|---|---|---|---|---|---|---|
| Prototype selection | `selection.PrototypeSelector` (445), `select_fixed_random` (171), `select_kmedoids` (217), `select_kmedoids_bank` (388); `selection_geometry.build_parent_distance_matrix` (238); `model_six_step.initialize_prototypes` (223), `maybe_refresh_prototypes` (547), `refresh_prototypes_after_best_stage` (562) | `GraphCandidate` list + class distance matrix `[n_c,n_c]` → `PrototypeBank` of real class-matched parents | `prototypes.k_per_class`, `selection.{strategy,seed,refresh_at,refresh_after_best,symmetry_atol}` | none | `test_selection.py`, `test_selection_geometry.py`, `test_model_six_step.py` | trainer event call sites (784, 932); cache dir from runner |
| Instance/prototype masking | `masking.EdgeMasker` (569), `gumbel_sigmoid_sample` (183), `mass_matched_topk_mask` (207), `endpoint_membership` (250), `role_node_mass` (405), `build_rationale_batch` (492), `arc_gates_from_undirected` (625); `model_six_step._score_mask` (1125), `_node_participation` (1086), `_encode_masked_role` (1267) | Node/edge features + topology → edge logits/prob/hard mask, node participation; literal or ST-differentiable rationale batch | `masking.structural.{hidden_dim,init_retention,tau}`, stage `instance_mask`/`prototype_mask` | `losses.probability_mass_loss`, `bernoulli_kl_loss` | `test_masking.py` (42), `test_model_six_step.py` | `records` (mask outputs), `a0_diagnostics` |
| Graph encoding | `encoder.CanonicalGINEncoder` (179), `CanonicalGINEEncoder` (224), `ContextEncoder` (281), `RationaleBatchNorm1d` (39); `node_features.prepare_context_batch` (53), `prepare_rationale_features` (81) | PyG `Batch` → `NodeEncoding(node_embeddings [G,N,D], node_validity)` | `model.{context_encoder,rationale_encoder,structural_features}` | none | `test_encoder.py` (29) | none |
| Similarity | `similarity.embedding.task_readout` (26), `CosineSimilarity` (50), `SquaredEuclideanSimilarity` (90); `similarity.base.ComparisonView` (32), `SimilarityResult` (65), `reshape_pairs` (126) | Two `ComparisonView`s → `distance/score [B,C,K]` | `similarity.type` | separation margin calibration (config) | `tests/similarity/*` (33), `test_model_six_step.py` | `selection_geometry` recomputes cosine/Euclidean |
| Prototype score aggregation | `prediction.MeanAggregator` (84), `LearnedNonnegativeLinearPredictor` (109), `NormalizedWeightAggregator` (139), `build_aggregator` (185); `model_six_step` step 6 (`self.predictor(result.score, exclude=...)`, L1515) | `[B,C,K]` similarity + exclusion mask → `[B,C]` class scores | `aggregation.type`, `prototypes.self_match` | none | `test_prediction.py` (14) | none |
| Class prediction | `prediction` softmax/argmax inside aggregators; `model_six_step.forward_detailed` (1349) returns `PredictionOutput` | scores → probabilities → label | - | CE in `trainer._train_batch` (439-443) | `test_model_six_step.py`, `test_prediction.py` | none |
| Loss computation & regularization | `losses.evaluate_schedule` (13), `probability_mass_loss` (40), `bernoulli_kl_loss` (55), `build_role_loss` (73); `prototype_losses.{clustering_loss,separation_loss,diversity_loss}` (46-120); `trainer._train_batch` (410), `_add_prototype_terms` (528); feature expected-L0 (`trainer.py:470-489`) | probabilities/valid edges, `[B,C,K]` distances, labels → scalar loss | stage `objective.*`, `prototype_terms.*`, `feature_selection.{regularization_weight,instance_weight,prototype_weight}` | CE, retention, feature L0, clustering, separation, diversity | `test_losses.py`, `test_prototype_losses.py`, `test_trainer_objective.py` | `stages.StageSpec.objective` |

**Duplicated computations found:** cosine/gram math in `similarity/embedding.py:47`, `selection_geometry.py:119-121`, `prototype_losses.py:111-115`, `evaluation.py:643-653`, `metrics/prototypes.py:140-147`; squared Euclidean in 3 places; task readout recomputed in `trainer.py:586`, `evaluation.py:642`, `records.py:618`, `selection_geometry.py:118`; logistic noise in `masking.py:173` and inlined in `feature_selection.py:118-125`; model-method twins in `model_six_step.py` (see §1).

**Extensibility today (exact files a developer must touch):**

| Goal | Files to modify |
|---|---|
| New loss term | `config.py` (`LossConfig` 637 / `PrototypeTermsConfig` 620 / enums), `stages.py:84-91`, `losses.py` or `prototype_losses.py`, `trainer.py:29-36,410-526,528-593`, tests |
| New structural masking method | `config.py` (`StructuralMaskingConfig` 378), `masking.py` (EdgeMasker/sampler/top-k/membership/literal extraction), `model_six_step.py:130-141` (masker construction) and `_score_mask:1125-1174` (the single train/eval dispatch), `evaluation.mask_diagnostics:156`, `a0_diagnostics.py:43`, `tests/test_masking.py` |
| New similarity function | `similarity/base.py` (Protocol 88), `similarity/embedding.py` or new module, `similarity/__init__.py:10-14` (`build_similarity`), `config.py:40,342-362`, `selection_geometry.py:115-127` (fast path), `model_six_step.py:161-164` (`_needs_structure`), tests |
| New prototype selection algorithm | `config.py:39,174-244` (strategy enum + validation), `selection.py:463-502` (`PrototypeSelector` dispatch), `selection.py:171/217/388` (algorithms), `model_six_step.py:166-173,526-562`, `trainer.py:784,932`, `tests/test_selection.py` |

The extension cost is dominated by config validation and the hand-written `if/elif` dispatch in `trainer._add_prototype_terms`, `similarity.build_similarity`, `masking` and `selection`; there is no elaborate registry system, and none is needed.

### 2.4 Training, evaluation and reporting boundary

- **Mathematical objectives** live only in `trainer._train_batch`/`_add_prototype_terms`, `losses.py`, `prototype_losses.py`, and the model forward. `runner.py` computes no loss.
- **Optimization and stages**: `stages.py` (specs + checkpoint rule), `trainer._run_stage` (659), `_build_optimizer` (199), `_set_step_lr` (138), `_configure_trainability` (175), `_configure_bn_mode` (149).
- **Checkpoint selection/serialization**: `stages.select_stage_epoch_with_status` (136) called at `trainer.py:856`; `snapshot.py`; final `checkpoint.pt`/`prototype_bank.json` written by `outputs.py:133-137` from `runner.py:819-820`.
- **Duplication**: `evaluation.py` vs `metrics/` (accuracy, AUROC, mask resolution, prototype stats, NMI); `runner._evaluate` (254-265) is dead code duplicating `evaluate_state`; repeated inference passes after `collect_run_records` (rationale/faithfulness/prototype reports, slide payload, four-state panels).
- **Run-directory contract**: required files are enumerated in `outputs.py:86-103` (plus reporting files at 214-222 and A0 files at 223-231). Everything else (`coverage.json`, `comparison.json`, `spatial_clean_diagnostics.json`) is auxiliary.
- **CLI subcommands**: only `run/train` is backed by existing code; `report`, `audit`, `aggregate`, `diagnose logits`, `diagnose mutag-followup`, `sweep` are not.

### 2.5 Configuration inventory

Groups (all 43 dataclasses are in `config.py`):

| Configuration group | Purpose | Current complexity | Recommendation |
|---|---|---|---|
| `dataset` + simulation blocks | Source identity, root, split seed/policy, per-source params | 9 base fields + v0 sim (19) + v4 sim (22) + v1 sim (35, unwired) + BA block (2) | Keep per-adapter blocks; move them under dataset adapters; drop the unwired v1 block |
| `model.context_encoder` / `rationale_encoder` | Two encoders with enforced equality (config.py:667-676) | 7 + 7 fields | Collapse to one encoder block with optional role override |
| `model.prototypes` + `selection` | k, strategy, refresh events, barycenter | 3 + 8 + 5 | Keep k/strategy/seed/refresh; quarantine barycenter (rejected at selection.py:477) |
| `model.similarity` | Geometry | 3 + NodeOT 6 + FGW 9 | Keep `type`; move OT/FGW to an advanced section only if implemented |
| `model.aggregation` | Aggregator | 1 | Keep |
| `model.masking` | Structural masker | 3 | Keep |
| `model.feature_selection` | Hard-Concrete gates | 15 (7 validated-only/unused) | Keep enabled, reg weight, role weights, init retention, beta/gamma/zeta; drop pinned constants and unused `hidden_dim` |
| `model.structural_features` | Optional degree/clustering/core | 2 | Keep |
| `model` misc | task, semantics_version | 2 (semantics pinned) | Move pinned semantics into code |
| stage `objective` | CE weight + retention schedules + prototype terms | ~20 leaves/stage | Keep, with defaults and schedule shorthand |
| `optimizer` + stage `optimizer` | LR/WD/type/scheduler | 8 + 4, duplicated | Single optimizer block; stages override only what differs |
| `training` | seed, epochs, batch sizes, scheduler, device, stages | 8 + 13/stage | Remove `training.epochs` when stages exist; drop global scheduler (only control.py reads it) |
| stage `trainable` / `lr_scale` / `checkpoint` / BN | Per-stage controls | 6 + 6 + 5 + 2 per stage, mostly identical across stages | Defaults; global checkpoint block; `lr_scale` only when != 1 |
| `outputs` / `reporting` / `run` | Root path, reporting, run kind/purpose/A0 | 1 + 1 + 3 | Keep; make output root relative |

Reference YAML facts: 135/134/153 raw leaves (ba/mutag/spatial); MUTAG resolves to 218 leaves; 85 declared leaves are never set by any reference YAML; per-stage repeated identical leaves: 24×3 (ba), 24×3 (mutag), 21×2 (spatial).

**Minimal user-facing configuration sketch** (advanced path retains the current blocks):

```yaml
schema_version: 4
dataset: {name: mutag}                  # or ba2motifs / spatial_niche_v4_clean (+ simulation)
model:
  task: graph_classification
  encoder: {type: gin, hidden_dim: 64, num_layers: 5}
  prototypes: {k_per_class: 4, selection: {strategy: encoded, refresh_after_best: [ff]}}
training:
  seed: 0
  stages:
    - {stage_id: ff, epochs: 100, instance_mask: full,  prototype_mask: full}
    - {stage_id: mf, epochs: 100, instance_mask: learned, prototype_mask: full, instance_retention: 0.1}
    - {stage_id: mm, epochs: 150, instance_mask: learned, prototype_mask: learned,
       instance_retention: 0.2, prototype_retention: 0.2}
```

Fully resolved settings are already saved with every run (`outputs.py:130-131`); keep that invariant in any schema change.

### 2.6 Data and reproducibility inventory

- **Supported datasets** (`config.py:24-31`): `mutag` (PyG TUDataset; local `/repo/data/MUTAG/raw|processed` or network download), `ba2motifs` (pinned local `data/ba2motifs/BA_2Motifs.pkl`, SHA-checked at `datasets.py:262-267`), `spatial_niche_v0` (generated from `dataset.simulation`), `spatial_niche_v4_clean` (generated from `dataset.simulation_v4`), `synthetic_smoke*` (rejected by the loader, `datasets.py:596-600`).
- **Internal contract**: both tasks return `DatasetBundle` (`datasets.py:76-136`) over `GraphCandidate` (`selection.py:41`). Graph task = one whole `Data` graph; node task = one target-centred ego subgraph carrying `target_node_index`, `global_node_ids`, section metadata, coordinates, and a `global_nodes` slide table. Evaluation/reporting need graph ids, labels, class names, truth masks, stratum keys, gene names, and per-section hashes.
- **Splits**: stratified 70/15/15 by stratum (`runner.py:102-125`), section-heldout for v4-clean (`runner.py:138-166`), external JSON via `--split` with `SplitSpec` validation and an explicit legacy validation==test origin (`identity.py:48,93-97`).
- **What is missing from a fresh clone**: all data, all reference artifacts, a download/prepare script, tracked dataset metadata, and working non-`run` CLI commands.
- **Smallest practical interface** (recommendation, not implemented): a `DatasetAdapter` protocol `load(DatasetConfig) -> DatasetBundle` plus `validate(bundle)` and a per-dataset metadata manifest, registered in one dict; a `scripts/prepare_data.py` that downloads/prepares supported sources; a `scripts/import_custom_data.py` that reads a documented minimal format (graph-level: `Data(x [N,F], edge_index, optional edge_attr, y)`; node-level: points/coordinates + expression matrix + domain labels, from which the adapter builds ego subgraphs) and writes a validated artifact. Dataset-specific adapters keep their own source formats; the internal contract stays `DatasetBundle`.
- **Licensing/availability to verify later**: MUTAG (TU Dortmund / PyG hosting terms), BA-2Motifs provenance (pinned pickle of 6 MB created locally, SHA `1bc52c4e...`), and whether reference checkpoints may be redistributed.

### 2.7 Test inventory

| Test file | Lines | Functionality | Dependency |
|---|---:|---|---|
| `similarity/test_base.py` | 283 | View/result contracts, protocol, reshape | Unit |
| `similarity/test_embedding.py` | 245 | Readouts, cosine/Euclidean, gradients | Unit |
| `test_ba2motifs_identity.py` | 55 | Frozen dataset identity | Ref |
| `test_ba2motifs_inference.py` | 123 | Frozen checkpoint parity | Ref |
| `test_checkpoint_restoration.py` | 77 | Restore checkpoints/banks (3 datasets) | Ref |
| `test_cli_end_to_end_smoke.py` | 160 | Installed CLI, 3 stages ×1 epoch ×2 iters, reporting, artifacts | Ref + Train |
| `test_cli_entrypoint.py` | 93 | CLI parsing/wiring | Unit |
| `test_encoder.py` | 363 | Encoder math (29) | Unit |
| `test_feature_selection.py` | 246 | Hard-Concrete math (16) | Unit |
| `test_losses.py` | 153 | Schedule/retention losses (11) | Unit |
| `test_masking.py` | 464 | Masking primitives (42) | Unit |
| `test_metrics_reproduction.py` | 108 | Metrics from archived records | Ref |
| `test_model_six_step.py` | 271 | Six-step equations (9) | Unit |
| `test_mutag_identity.py` | 70 | Frozen dataset identity | Ref |
| `test_mutag_inference.py` | 126 | Frozen checkpoint parity | Ref |
| `test_prediction.py` | 191 | Aggregators (14) | Unit |
| `test_prototype_losses.py` | 140 | Prototype terms (10) | Unit |
| `test_records_reproduction.py` | 116 | Records round-trip + fresh traversal parity | Ref |
| `test_reporting_baselines.py` | 61 | Re-render figures | Ref |
| `test_reporting_bundle.py` | 74 | Bundle round-trip/render | Ref |
| `test_reporting_export.py` | 148 | Re-export bundles | Ref |
| `test_runner_reporting_integration.py` | 212 | Full writer/reporting/finalize path | Ref |
| `test_runner_wiring.py` | 82 | Runner contract, failure marker | Ref |
| `test_selection.py` | 178 | Random/k-medoids/refresh/bank | Unit |
| `test_selection_geometry.py` | 177 | Distance blocks/cache | Unit |
| `test_spatial_diagnostics.py` | 109 | Spatial diagnostics vs archive | Ref |
| `test_spatial_identity.py` | 41 | Frozen dataset identity | Ref |
| `test_spatial_inference.py` | 160 | Frozen checkpoint parity | Ref |
| `test_trainer_epoch_control.py` | 214 | Seeds, scheduler, checkpoint rule, short loop | Ref + partial train |
| `test_trainer_objective.py` | 237 | Objective/gradient parity, 8 cases | Ref |
| `test_trainer_single_batch.py` | 174 | One real step, 4 cases | Ref + Train |
| `test_trainer_trainability.py` | 206 | Frozen/trainable groups | Ref |
| `test_training_optimizer.py` | 81 | State-safe Adam | Unit |

Summary: 14 unit-math files, 20 reference-dependent files, 1 true end-to-end training test, 0 tests for config validation, `control.py`, `evaluation.py`, `provenance.py`, `snapshot.py`, `a0_diagnostics.py`, most of `reporting/`/`metrics/`, or the spatial v0 dataset.

---

## 3. Proposed target architecture

Principles: keep proven implementations, separate *mathematics* from *infrastructure* by explicit interfaces, do not create a registry framework. The tree is a proposal, not final.

```
src/prototrim2/
  __init__.py               # public API: ProtoTRIM2, load_config
  cli.py                    # only commands that exist
  config.py                 # schema + validation + serialization (one file; prune fields)
  identity.py
  provenance.py
  outputs.py                # run-directory contract
  records.py                # canonical evaluation records
  runner.py                 # orchestration only (no metric math)

  model/
    __init__.py             # ProtoTRIM2
    core.py                 # six-step forward, from model_six_step.py minus dead code
    encoder.py
    masking.py
    selection.py            # prototype strategy + bank
    selection_geometry.py
    similarity.py           # base protocol + cosine/sqeuclidean (split only if OT/FGW returns)
    aggregation.py          # prediction.py
    losses.py               # losses.py + prototype_losses.py
    features.py             # feature_selection.py + node_features.py

  training/
    __init__.py
    trainer.py
    stages.py
    optim.py
    snapshot.py

  data/
    __init__.py             # DatasetBundle, DatasetAdapter, registry, load_dataset, validate
    mutag.py
    ba2motifs.py
    spatial.py              # v4-clean (+ v0 if retained) adapters
    simulation.py           # shared generator math actually used

  evaluation/
    __init__.py
    metrics.py              # ONE implementation of accuracy/bacc/AUROC/mask stats/...
    reports.py              # evaluation.py panels + rationale/prototype/faithfulness

  reporting/                # keep existing modules; remove dead helpers
  diagnostics/              # a0_diagnostics.py + spatial diagnostics (optional)

scripts/
  prepare_data.py           # download/prepare supported datasets
  import_custom_data.py     # user-provided graph/spatial import + validation
```

**Keep separate**: model vs trainer vs runner vs records/reporting (clear boundaries that already work); similarity protocol; masking primitives; optimizer/snapshot.
**Merge**: `evaluation.py` metric math with `metrics/`; `losses.py`+`prototype_losses.py`; `feature_selection.py`+`node_features.py`; per-dataset loaders out of the 997-line `datasets.py`; duplicated edge/truth helpers in `records.py` and `evaluation.py`.
**Remove**: shadowed/dead model methods, unreferenced helpers (`selection.stable_seed`, `selection_geometry._view_at`, `runner._evaluate`, `runner._diagnostic_summary`, `evaluation._edge_retention`, `evaluation.aggregate_fold_metrics`, `outputs.write_reporting_manifest`, `baseline_figures.merge_run_figures`, `metrics/resolution.resolution_distribution`, `metrics/run.headline_scalars`), stale `__pycache__`, tracked `egg-info`, broken CLI subcommands (unless restored).
**Quarantine/investigate**: `node_ot`/`fgw`/`barycenter_diverse` config surface, `simulation_v4.py` full generator, `simulation_visium.py` v1 generator, `control.py` run kind.

**Estimated reductions** (labeled estimates, from measured counts): source modules 62 → ~40-45; source lines 20,194 → ~16,000-17,500; config declared fields 253 → ~150-170; reference resolved leaves 218 → ~150; tests 33 files → ~20-22 files with equal or better coverage.

---

## 4. Prioritized simplification opportunities

| # | Change | Complexity reduction | Math clarity | Effort | Risk | Extensibility | Flags |
|---|---|---|---|---|---|---|---|
| 1 | Remove shadowed/dead model methods and unreferenced helpers | High (~600-900 lines est.) | High | Low | **Low** | Neutral | No math/RNG change; run_id changes via code fingerprint |
| 2 | Truth-up CLI (delete or restore missing subcommands) | High | Medium | Low- Medium | Low | Medium | User-facing contract change |
| 3 | One metric implementation (`evaluation` uses `metrics/`) | High | Medium | Medium | Low- Medium | High | Must preserve metric values exactly |
| 4 | Consolidate per-dataset identity/inference/reporting tests into parametrized modules + shared fixtures | High (test count) | Neutral | Medium | Low | Medium | Coverage preserved only if all cases kept |
| 5 | Config pruning: remove pinned constants from YAML surface, defaults for stage boilerplate, single optimizer/scheduler/checkpoint location | High | Medium | Medium | Medium | High | **Changes experiment_signature and config.yaml artifacts** |
| 6 | Data interface + `prepare_data.py`/custom import + tracked fixtures | High (reproducibility) | Neutral | Medium- High | Medium | High | Data provenance decisions |
| 7 | Quarantine unreachable geometry (node_ot/fgw/barycenter) or complete it | Medium | High | Low (remove) / High (complete) | Low- Medium | High | Removing config keys changes identity |
| 8 | Split `model_six_step.py` into core + feature/masking/selection bridges | Medium | High | Medium- High | Medium- High | High | File moves change code fingerprint; attribute renames would break checkpoint keys |
| 9 | Merge/relocate package layout (`model/`, `training/`, `data/`, ...) | Medium | High | High | **High** | High | Import paths, run_id, source hash |
| 10 | Consolidate spatial simulation stack | Medium | Low | Medium | Medium | Low | Dataset identity hashes must stay stable |

**Do first (low risk, high value):** 1, 2, 4. **Do carefully:** 3, 5, 6. **Last:** 8, 9, 10.

**Explicitly flagged as potentially changing established behavior:** any config schema change (#5, #7) alters `experiment_signature` and saved `config.yaml`; any code move/removal alters `run_id` because `outputs.run_id` includes `_code_fingerprint()` (`outputs.py:19-39`). Checkpoint loading is safe as long as module attribute names (`model.context_encoder`, ...) are unchanged; renaming attributes breaks `state_dict` keys. Dataset/seed/split changes would alter data hashes and are not proposed.

---

## 5. Recommended implementation roadmap

Each phase is independently verifiable; the CLI workflow is preserved throughout. Validation should use fast unit tests plus the single end-to-end smoke test; full benchmark reruns only at gates.

### Phase 0 - Freeze the contract (no code change)
- **Files**: none. Capture a baseline: run the current fast suite, `pytest --collect-only`, archive the three `runs/prototrim2/confirm/*` outputs and `references/*`.
- **Acceptance**: a recorded baseline (passing/failing tests, artifact hashes) exists to compare later.

### Phase 1 - Dead code and shadow removal (recommended first)
- **Files**: `model_six_step.py` (L630-830 duplicates), `selection.py` (`stable_seed`), `selection_geometry.py` (`_view_at`, unreachable `aligned_pair_distances` branch), `runner.py` (`_evaluate` 254-265, `_diagnostic_summary` 993-1001), `evaluation.py` (`_edge_retention` 73-75, `aggregate_fold_metrics` 696-708), `outputs.py:199-200`, `baseline_figures.py:201-209`, `metrics/resolution.py:146-152`, `metrics/run.py:115`, `feature_selection.py:30`, stale `__pycache__`, tracked `src/prototrim.egg-info`.
- **Simplification**: ~600-900 lines removed (estimate); one implementation of each model method remains.
- **Risks/dependencies**: none for math; run_id changes (code fingerprint). Verify no name is accessed dynamically (`getattr`) before deleting.
- **Required validation**: unit math tests (`test_model_six_step`, `test_masking`, `test_selection*`, `test_encoder`, `test_prediction`, `test_losses`, `test_prototype_losses`), reference inference/records tests, and the CLI smoke test.
- **Acceptance**: all tests that pass today still pass; forward outputs on frozen checkpoints are bit-identical (records parity); no source file references a deleted symbol.

### Phase 2 - CLI truth-up
- **Files**: `cli.py` (and `README.md` later).
- **Changes**: delete the `report`, `audit`, `aggregate`, `diagnose logits`, `diagnose mutag-followup`, `sweep` subparsers unless sources are recovered from another branch/tag; or restore the modules first. Reimplementing `audit` from `outputs.py`'s contract is cheap and valuable if desired.
- **Validation**: `test_cli_entrypoint.py`; `prototrim2 --help`; one smoke run.
- **Acceptance**: every advertised subcommand either works or is gone; `run/train` unchanged.

### Phase 3 - Single evaluation/metric layer
- **Files**: `evaluation.py`, `metrics/*`, `diagnostics/spatial.py`, `diagnostics/spatial_v4_clean_witness.py`, `reporting/evidence.py`, `records.py`, `runner.py`, `reporting/run_reporting.py`.
- **Changes**: implement accuracy/balanced accuracy/AUROC/mask resolution/prototype statistics/NMI once in `metrics/` (or a shared `evaluation/metrics.py`), have `evaluation.py`, diagnostics and reporting consume it; reuse `records._role_unique_edges`/`collapse_arc_truth`; compute spatial diagnostics once and pass them through.
- **Risks**: numeric differences (sklearn vs numpy edge cases, NaN semantics). Lock with parity tests against archived `metrics.json`/`evaluation.json`.
- **Validation**: `test_metrics_reproduction`, `test_records_reproduction`, `test_spatial_diagnostics`, `test_runner_reporting_integration`, smoke test.
- **Acceptance**: identical metric values on archived records; one implementation per metric.

### Phase 4 - Config minimal core
- **Files**: `config.py`, `stages.py`, `trainer.py` (fallbacks), `runner.py` (scheduler), `control.py`, the three reference YAMLs, plus a new `test_config.py`.
- **Changes**: single optimizer block; one scheduler location; global checkpoint policy; stage defaults (`lr_scale`, BN, trainable); remove `training.epochs` when stages exist; prune pinned constants to code constants; drop unused feature-selection `hidden_dim`/fixed fields; decide OT/FGW/barycenter surface; bump `schema_version` and keep a migration path for archived configs.
- **Risks**: changes experiment signatures and saved config; must not change training behavior. Verify by loading each reference config, resolving to the same effective `StageSpec` and rerunning smoke + objective parity tests.
- **Validation**: new config tests (round-trip, unknown/legacy key rejection, defaults), `test_trainer_objective`, `test_trainer_epoch_control`, smoke test.
- **Acceptance**: reference experiments still run and produce equivalent metrics; resolved config is still saved fully; 253 → ~170 fields or fewer (estimate).

### Phase 5 - Data interface and reproducibility
- **Files**: `datasets.py` (split), new `data/` adapters, `scripts/prepare_data.py`, `scripts/import_custom_data.py`, `runner.py`, README, tracked metadata/manifest.
- **Changes**: adapter protocol + validation; download/prepare script for MUTAG and BA-2Motifs; custom-data importer with schema validation; relative output roots; decide fate of `simulation_v4.py`/`simulation_visium.py` v1.
- **Risks**: dataset identity hashes must remain stable; licensing.
- **Validation**: identity tests, split tests, smoke test from a clean checkout-like environment.
- **Acceptance**: fresh clone → `uv sync` → `prepare_data` → run works for all three references; splits and dataset hashes match archived ones.

### Phase 6 - Test-suite consolidation and coverage
- **Files**: `tests/`.
- **Changes**: parametrize identity/inference/reporting-parity families; share reference fixtures; add `test_config.py`, tests for `evaluation`, `provenance`, `snapshot`, `a0`, spatial v0, reporting-disabled and A0-enabled paths; mark reference-dependent tests so a fresh clone can run the unit suite.
- **Validation**: coverage comparison against Phase 0 baseline.
- **Acceptance**: ~20-22 files, every behavior currently covered still covered; one e2e smoke; unit suite runs without `references/`.

### Phase 7 - Package restructure
- **Files**: all of `src/`.
- **Changes**: apply the target tree; keep import attributes/state_dict names unchanged; update pyproject packaging; add `src/prototrim2/__init__.py`.
- **Risks**: highest - import paths, code fingerprint, pickle/checkpoint compatibility (torch saves full module paths in checkpoints: moving classes can break `torch.load` of archived checkpoints). Verify checkpoint loading before/after.
- **Validation**: full fast suite + all reference inference tests + smoke.
- **Acceptance**: identical outputs from archived checkpoints; CLI unchanged; no import cycles.

### Phase 8 - Documentation
- `README.md` (install with uv, prepare data, quick start, run directory), `docs/configuration.md`, `docs/mathematics.md` (equations → module:line → tests), and a short `docs/data.md`.

---

## 6. Decisions requiring discussion

| # | Decision | Alternatives | Pros | Cons | Recommended default |
|---|---|---|---|---|---|
| D1 | CLI surface | (a) delete unimplemented subcommands; (b) reimplement `report/audit`; (c) restore sources from elsewhere | (a) honest and small; (b) restores useful workflows | (a) loses regeneration/audit; (b) effort | **(a) now, (b) later for `audit`/`report`**; ask if sources exist elsewhere |
| D2 | Reference artifacts (35 MB, git-ignored) | (a) track via LFS; (b) regenerate small fixtures; (c) keep local-only and skip tests when absent | (a) exact parity; (b) small; (c) no repo growth | (a) repo size; (b) parity not exact; (c) fresh-clone tests fail | **(b) + (c)**: tracked small fixtures for math/reporting; full artifacts optional via script |
| D3 | Config identity compatibility | (a) preserve old signatures with a compat layer; (b) break identity and bump schema | (a) old runs reproducible; (b) simple | (a) keeps complexity; (b) archived signatures unreproducible | **(b)**, bump to schema 4, document migration |
| D4 | Unreachable model features (OT/FGW/barycenter) | (a) remove config surface, keep similarity protocol; (b) implement fully; (c) leave validated but unreachable | (a) honest; (b) extensibility; (c) no work | (a) loses a planned feature; (b) large effort | **(a) with a documented extension point**; revisit if there is an active research need |
| D5 | Spatial simulator set | (a) keep v0 + v4-clean only; (b) keep all four; (c) consolidate into one generator | (a) clear; (c) less code | (a) loses v4/visium variants; (c) risks dataset identity | **(a)**; confirm whether v0 is still used |
| D6 | A0 diagnostics/reporting defaults | (a) optional, default off; (b) always on for canonical runs | (a) fast tests; (b) complete artifacts | (a) canonical run differs from reference; (b) slow | **(a)** with the reference configs demonstrating both |
| D7 | `run_id` code fingerprint | (a) keep; (b) drop from run id | (a) provenance; (b) stable directory names across refactors | (a) every refactor changes run dirs | **Keep**, document that run ids change on code change |
| D8 | Custom-data contract | (a) graph-level PyG `Data` + node-level points/expression adapter; (b) AnnData only; (c) CSV only | (a) general, matches model; (b) spatial-friendly | (a) more work | **(a)** with a thin AnnData/CSV importer |
| D9 | Keep `control.py` run kind | (a) keep and test; (b) remove | (a) scientific baseline; (b) less code | (a) untested today; (b) loses baseline | **Investigate first** (confirm it was used in published comparisons) |

---

## 7. Recommended first refactoring phase

**Phase 1 - Dead code and shadow removal**, optionally combined with the test-consolidation groundwork.

It offers the best combination of simplicity, safety and value: it removes an estimated 600-900 lines (including a full duplicated earlier generation of the six-step model) without touching configuration, RNG, optimization, serialization or dataset identity; it is verifiable with the existing frozen-checkpoint inference and records-parity tests plus the CLI smoke test; and it makes `model_six_step.py` materially easier to read before any deeper architectural work. The only behavioral side effect is that `run_id` changes through the code fingerprint, which is expected and should be documented. Once the baseline is frozen (Phase 0), this phase is low-risk and unlocks clearer subsequent phases (metric consolidation, config pruning, data interface).
