# ProtoTRIM2

ProtoTRIM2 is a self-interpretable graph neural network for graph- and
node-level classification. It explains each prediction with **twin rationale
masks** -- one for the input instance and one for the class prototypes it is
compared against -- and predicts by aggregating instance-prototype
similarities.

The computation has six steps:

1. Select the prototype parent examples for the current prototype bank.
2. Encode the input instance and the prototype parents with a shared graph
   encoder.
3. Mask edges into instance and prototype rationales.
4. Re-encode the masked rationales with a rationale encoder.
5. Compare instance and prototype rationales with a similarity geometry.
6. Aggregate prototype scores into class scores, probabilities and labels.

Prototype bank initialization/refresh happens outside ordinary forward
propagation. See [`docs/mathematics.md`](docs/mathematics.md) for the equations
and their code.

## Requirements

- Python 3.10 (`>=3.10,<3.11`; `uv` installs it from `.python-version`)
- [uv](https://docs.astral.sh/uv/) for the environment
- Dependencies are declared in `pyproject.toml` (PyTorch, PyTorch Geometric,
  NumPy, SciPy, scikit-learn, PyYAML, NetworkX, Matplotlib, tqdm)

## Installation

```bash
git clone <repository-url>
cd <repository>
uv sync
```

`uv sync` creates `.venv`, installs the dependencies and the `prototrim2`
console script.

## Quick start

### Synthetic spatial data (offline, no downloads)

The Clean Spatial v4 dataset is generated deterministically by the loader from
the YAML configuration, so this works without network access:

```bash
uv sync
uv run prototrim2 run --config configs/spatial_smoke.yaml
```

`configs/spatial_smoke.yaml` is a fast validation configuration. Use
`configs/spatial.yaml` for a full experiment.

### MUTAG

MUTAG is obtained through PyTorch Geometric's official TUDataset downloader:

```bash
uv run python scripts/prepare_data.py --dataset mutag
uv run prototrim2 run --config configs/mutag.yaml
```

The preparation step is idempotent: an already-prepared dataset is reused. It
writes a provenance manifest to `data/MUTAG/prototrim2_manifest.json` and
verifies the canonical content hash recorded by the maintained configuration.

### BA-2Motifs

The BA-2Motifs artifact is a pinned local pickle and is **not** downloaded
automatically. Supply it explicitly (the script verifies its SHA-256):

```bash
uv run python scripts/prepare_data.py --dataset ba2motifs --source /path/to/BA_2Motifs.pkl
uv run prototrim2 run --config configs/ba2motifs.yaml
```

See [`docs/data.md`](docs/data.md) for all dataset options.

## Experiment outputs

Every run is written atomically to

```
<outputs.root>/<dataset>/<run_id>/
```

`outputs.root` defaults to `runs/prototrim2/six_step_v1` (the maintained
configurations use `runs`), and `run_id` is a hash of the resolved
configuration, the split and a source fingerprint. A run directory contains:

| Artifact | Meaning |
|---|---|
| `config.yaml` | Fully resolved configuration actually used |
| `checkpoint.pt` | Final selected model parameters |
| `prototype_bank.json` | Selected prototype parents and refresh history |
| `training_history.json` | Per-epoch losses, validation metrics and mask diagnostics |
| `evaluation.json` | Test-partition prediction metrics |
| `metrics.json` | Headline metrics, generic diagnostics and dataset diagnostics |
| `split_ids.json` | Train/validation/test membership and split identity |
| `stage_panels.json`, `final_panel.json` | FF/MF/FM/MM state panels |
| `mask_summary.json` | Per-state mask retention summary |
| `dataset.json` | Dataset identity, counts and metadata |
| `extras/example_records.json` | Canonical `RunRecords` payload |
| `extras/diagnostics.json` | Rationale, prototype and dataset-specific diagnostics |
| `extras/examples/` | Exported rationale bundles (`example_*.json` + `.npz`) and `selection.json` |
| `extras/reporting_manifest.json` | Reported artifact manifest |
| `figures/` | Training curves, stage panel, prototype gallery, GT overlay, example rationale figures |
| `summary.json`, `run_manifest.json` | Human summary and completion manifest (written last) |
| `extras/a0_mask_health.json`, `extras/a0_training_stability.json` | Only when `run.a0_diagnostics: true` |

An unfinished run is kept as `<run_id>.incomplete` (renamed to
`<run_id>.incomplete.diagnostics` on failure with a `.failure` marker), so a
finalized directory always satisfies the artifact contract.

## Development and testing

```bash
uv run pytest -m "not cli"                                   # fast math/data/config units
uv run pytest tests/test_cli_end_to_end_smoke.py -q --tb=short # primary CLI regression gate
uv run pytest -m spatial                                     # spatial node-classification smoke
uv run pytest                                                # complete permanent suite
```

The CLI tests execute the real installed entry point; nothing is mocked.

## Documentation

- [`docs/configuration.md`](docs/configuration.md) -- YAML options and stage semantics
- [`docs/mathematics.md`](docs/mathematics.md) -- the six steps, objective and code/test map
- [`docs/data.md`](docs/data.md) -- supported datasets, preparation and custom-data formats
