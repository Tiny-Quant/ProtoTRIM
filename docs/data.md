# Data guide

ProtoTRIM2 consumes every dataset through one internal contract, regardless of
its original file format. Source adapters live in
[`src/prototrim2/data/`](../src/prototrim2/data/).

## Internal dataset contract

`load_dataset(DatasetConfig)` returns a `DatasetBundle`
([`data/bundle.py`](../src/prototrim2/data/bundle.py)):

| Field | Meaning |
|---|---|
| `name`, `task` | Dataset identifier and `graph_classification` / `node_classification` |
| `examples` | `GraphCandidate`s: `graph_id`, integer `label`, PyG `Data`, optional `source_graph_id`/`target_node_id` |
| `num_classes`, `input_dim`, `edge_dim` | Shapes derived from the examples |
| `metadata` | Dataset-specific provenance and feature metadata |
| `truth` | Optional `{graph_id: {"node_truth": [...], "edge_truth": [...]}}` |
| `example_metadata` | Optional per-example metadata (niche, archetype, target node, ...) |
| `strata` | Optional split strata keys |
| `coordinates`, `node_domains` | Optional spatial arrays per ego example |
| `global_nodes` | Optional whole-section node table for slide reporting |

Graph tasks use one whole graph per example. Node tasks use one
**target-centred ego graph**: the `ego_hops`-hop computation graph of a target
node, with `target_node_index` and `global_node_ids` stored on the `Data`.

## Supported datasets

### MUTAG (graph classification)

Source: PyTorch Geometric's `TUDataset(name="MUTAG")` (188 graphs, 7 node
features, 4 bond features, 2 classes). It is downloaded on first use or read
from `data/MUTAG/`.

```bash
uv run python scripts/prepare_data.py --dataset mutag
uv run prototrim2 run --config configs/mutag.yaml
```

Preparation validates the dataset, records the canonical content hash and
writes `data/MUTAG/prototrim2_manifest.json`. Requires network access only if
the data is not already present. `dataset.content_sha256` optionally pins the
content (required when A0 diagnostics are enabled for MUTAG).

### BA-2Motifs (graph classification, ground-truth motif)

Source: the pinned DIG/PGExplainer `BA_2Motifs.pkl` (1000 graphs, 25 nodes,
10 constant node features, 500 per class, planted 5-cycle or house motif).
**It is not downloaded automatically.** The repository only accepts the exact
pinned artifact, verified by SHA-256
(`1bc52c4e...5ad25`) on every load.

```bash
# Supply the artifact once (verified and installed under data/ba2motifs/):
uv run python scripts/prepare_data.py --dataset ba2motifs --source /path/to/BA_2Motifs.pkl
uv run prototrim2 run --config configs/ba2motifs.yaml
```

The loader also verifies that each graph's motif structure matches its label
and provides node/edge truth used by motif-AUC and reporting.

### Synthetic spatial niche simulation (canonical, node classification)

`spatial_niche_v4_clean` is generated deterministically **at load time** from
the YAML configuration -- there is no separate preparation step. Hexagonal spot
lattices, domain programs, gene expression and validated ground-truth
witnesses are produced by
[`data/spatial_simulation.py`](../src/prototrim2/data/spatial_simulation.py)
using shared geometry from
[`data/spatial_geometry.py`](../src/prototrim2/data/spatial_geometry.py).

```bash
uv run prototrim2 run --config configs/spatial_smoke.yaml   # fast validation
uv run prototrim2 run --config configs/spatial.yaml         # maintained experiment
```

The generator is seeded by `dataset.simulation_v4.seed` and split by
`split_policy: section_heldout` (whole sections are held out). Fully offline.
The bundle supplies coordinates, a slide table, program/feature groups and
node/edge truth.

### Legacy spatial niche simulation (node classification)

`spatial_niche_v0` is still supported through `dataset.simulation` plus
`dataset.ego_hops`:

```yaml
dataset:
  name: spatial_niche_v0
  ego_hops: 2
  simulation: {seed: 0, n_side: 40, num_domains: 3}
```

It is retained for research use but is not part of the maintained experiments;
its generator lives in
[`data/spatial_niche_v0.py`](../src/prototrim2/data/spatial_niche_v0.py).
Generation is integrated with loading and is offline.

## Custom datasets

Custom data is imported once into a ProtoTRIM2 artifact, then selected with
`dataset.name: custom` and `dataset.custom.artifact_path`. The artifact is
validated on load and its SHA-256 may be pinned.

### Custom graph data

Input is a **trusted** PyTorch Geometric `.pt` file containing a `Data` object,
a list of them, or `{"graphs": [...], "class_names": {...}}`. Each graph needs:

- `x` -- `[N, F]` finite node features (required)
- `edge_index` -- `[2, E]` directed arcs (required)
- `y` -- graph label (required)
- `edge_attr` -- `[E, De]` edge features (optional)
- `node_truth` / `edge_truth` -- rationale annotations (optional)
- `graph_id` -- stable identifier (optional; otherwise `graph_<index>`)

```bash
uv run python scripts/import_data.py graph \
  --input graphs.pt --output data/my_graphs --trusted
```

`--trusted` is mandatory because unpickling PyG objects executes code; only use
files you trust. The importer validates every graph, writes `dataset.pt` and a
manifest (`prototrim2_manifest.json`), and the loader reads the normalized
artifact with `weights_only=True`.

```yaml
dataset:
  name: custom
  custom: {artifact_path: data/my_graphs}   # directory or dataset.pt
model:
  task: graph_classification
```

### Custom spatial data

Input is a directory of portable arrays:

| File | Shape | Required |
|---|---|---|
| `features.npy` (or `features.npz` key `features`) | `[N, F]` float | yes |
| `labels.npy` | `[N]` int domain labels | yes |
| `coordinates.npy` | `[N, 2]` float | recommended |
| `edge_index.npy` | `[2, E]` int | optional; otherwise kNN from coordinates |
| `sections.npy` | `[N]` int section ids | optional (one section) |
| `targets.npy` | `[N]` bool | optional (all nodes) |
| `gene_names.txt` | one name per feature | optional |
| `class_names.txt` | one name per class | optional |
| `node_truth.npy` / `edge_truth.npy` | rationale truth | optional |
| `noise_feature_indices.npy` | known nuisance channels | optional |

```bash
uv run python scripts/import_data.py spatial \
  --input raw_spatial --output data/my_spatial --knn 6
```

The importer validates indices, finiteness and label ranges, builds symmetric
kNN connectivity per section when `edge_index` is absent, and writes
`dataset.npz` plus a manifest. At load time the adapter builds target-centred
ego graphs from `dataset.ego_hops`, reusing the same ego/metadata semantics as
the synthetic spatial datasets.

```yaml
dataset:
  name: custom
  ego_hops: 1
  custom: {artifact_path: data/my_spatial}
model:
  task: node_classification
  context_encoder: {type: gin, hidden_dim: 8, num_layers: 2}  # ego_hops = layers - 1
```

## Optional ground truth and unavailable diagnostics

Rationale truth is optional for ordinary training. When it is absent:

- motif AUC and edge-based rationale diagnostics are reported as not
  applicable/unavailable;
- the rationale report is unavailable (no edge truth to score);
- reporting falls back to coverage selection instead of evidence selection;
- feature-selection diagnostics require an active feature mask, noise
  rejection requires declared noise indices, and semantic specialization
  requires niche metadata.

Predictions, losses, retention and prototype diagnostics still work.

## Validation, checksums and identity

`validate_dataset_bundle` runs on every load and checks unique graph ids,
`[N, F]` finite features matching `input_dim`, valid `[2, E]` connectivity,
edge-attribute consistency, label range, target-node metadata for node tasks,
truth length alignment, coordinate alignment and slide-table consistency.

Benchmark inputs are pinned by SHA-256 (BA-2Motifs artifact, MUTAG content
hash, custom artifact optionally). Manifests record source, counts, shapes,
hashes and preparation settings; paths are kept relative where possible.

## Splits and prototype eligibility

- Default `example_stratified`: 70/15/15 per stratum (class for graph tasks,
  domain/niche or archetype for spatial tasks), seeded by `dataset.split_seed`
  (falling back to `training.seed`).
- `section_heldout` (Clean Spatial v4 only): whole sections are split.
- External splits: `--split split.json` with
  `{train, validation, test}` or legacy `{train_ids, test_ids}`; members are
  validated against real graph ids and partitions must be disjoint (the legacy
  two-way form is recorded explicitly because validation reuses test).

Before training, the runner verifies that every class has at least
`k_per_class` training examples so that the prototype bank can be seeded.
