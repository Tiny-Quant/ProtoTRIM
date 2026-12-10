"""Data preparation, custom-dataset and reproducibility tests.

Covers deterministic synthetic generation, the internal dataset contract,
stable identities, split handling, custom graph/spatial conversion and one
complete CLI experiment on a prepared custom dataset.  It needs no archived
checkpoints or reference artifacts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from prototrim2.config import SpatialNicheV4SimulationConfig, load_config, resolve_config
from prototrim2.data import DatasetBundle, load_dataset, validate_dataset_bundle
from prototrim2.identity import SplitSpec
from prototrim2.records import records_from_payload, records_to_payload
from prototrim2.runner import _validate_training_classes
from prototrim2.model.selection import GraphCandidate
from prototrim2.data.spatial_simulation import generate_clean_sections

ROOT = Path(__file__).resolve().parents[1]
BA2MOTIFS = ROOT / "data" / "ba2motifs" / "BA_2Motifs.pkl"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def import_data():
    return _load_script("import_data")


@pytest.fixture(scope="module")
def prepare_data():
    return _load_script("prepare_data")


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _tiny_graphs() -> list[Data]:
    graphs = []
    for index in range(6):
        label = index % 2
        nodes = 5 + index % 2
        x = torch.linspace(-1.0, 1.0, nodes * 4).reshape(nodes, 4).clone()
        ring = torch.tensor([[j, (j + 1) % nodes] for j in range(nodes)]).t()
        edge_index = torch.cat([ring, ring.flip(0)], dim=1)
        data = Data(x=x, edge_index=edge_index, y=torch.tensor([label]))
        data.graph_id = f"tiny_{index:02d}"
        data.node_truth = torch.zeros(nodes, dtype=torch.bool)
        data.node_truth[0] = True
        data.edge_truth = torch.zeros(edge_index.size(1), dtype=torch.bool)
        data.edge_truth[0] = True
        graphs.append(data)
    return graphs


def _prepare_graph_dataset(tmp_path: Path, import_data) -> Path:
    source = tmp_path / "graphs.pt"
    torch.save(_tiny_graphs(), source)
    output = tmp_path / "graph_data"
    import_data.import_graph(
        argparse.Namespace(input=str(source), output=str(output), trusted=True, force=False)
    )
    return output


def _custom_config(artifact: Path, *, task: str = "graph_classification", ego_hops=None) -> dict:
    dataset = {"name": "custom", "custom": {"artifact_path": str(artifact)}}
    if ego_hops is not None:
        dataset["ego_hops"] = ego_hops
    return {
        "schema_version": 3,
        "dataset": dataset,
        "model": {
            "task": task,
            "semantics_version": "six_step_v1",
            "context_encoder": {"type": "gin", "hidden_dim": 8, "num_layers": 2},
            "prototypes": {"k_per_class": 2, "selection": {"strategy": "random"}},
        },
        "optimizer": {"type": "safe_adam", "learning_rate": 0.01},
        "training": {
            "stages": [
                {
                    "stage_id": "ff",
                    "instance_mask": "full",
                    "prototype_mask": "full",
                    "epochs": 1,
                    "trainable": {"context_encoder": True, "predictor": True},
                    "context_encoder": {"mode": "all"},
                    "context_batch_norm": {"affine": "train", "stats": "train"},
                }
            ]
        },
    }


def _prepare_spatial_dataset(tmp_path: Path, import_data) -> Path:
    raw = tmp_path / "raw_spatial"
    raw.mkdir()
    coordinates, labels, sections, features = [], [], [], []
    rng = np.random.default_rng(0)
    for section in range(4):
        side = 6
        xs, ys = np.meshgrid(np.arange(side), np.arange(side))
        coords = np.stack([xs.ravel() + section * 10, ys.ravel()], axis=1).astype(np.float64)
        count = coords.shape[0]
        domain = np.arange(count) % 3
        matrix = rng.normal(size=(count, 6)).astype(np.float32)
        matrix[:, 0] += domain
        coordinates.append(coords)
        labels.append(domain)
        sections.append(np.full(count, section))
        features.append(matrix)
    np.save(raw / "coordinates.npy", np.concatenate(coordinates))
    np.save(raw / "labels.npy", np.concatenate(labels))
    np.save(raw / "sections.npy", np.concatenate(sections))
    np.save(raw / "features.npy", np.concatenate(features))
    np.save(raw / "node_truth.npy", np.concatenate(labels) == 1)
    np.save(raw / "noise_feature_indices.npy", np.asarray([4, 5]))
    (raw / "gene_names.txt").write_text(
        "\n".join(f"gene_{i}" for i in range(6)) + "\n", encoding="utf-8"
    )
    output = tmp_path / "spatial_data"
    import_data.import_spatial(
        argparse.Namespace(input=str(raw), output=str(output), knn=4, force=False)
    )
    return output


# ---------------------------------------------------------------------------
# 1. Deterministic synthetic generation
# ---------------------------------------------------------------------------


def test_spatial_generation_is_deterministic():
    config = SpatialNicheV4SimulationConfig(
        num_sections=3, n_side=24, targets_per_scenario=2
    )
    first = generate_clean_sections(config)
    second = generate_clean_sections(config)
    assert [section.data_hash() for section in first] == [
        section.data_hash() for section in second
    ]
    assert [section.section_id for section in first] == [
        section.section_id for section in second
    ]


# ---------------------------------------------------------------------------
# 2-4. Internal contract, identities and splits
# ---------------------------------------------------------------------------


def _valid_bundle() -> DatasetBundle:
    data = Data(
        x=torch.ones(3, 2),
        edge_index=torch.tensor([[0, 1], [1, 2]]),
        y=torch.tensor(0),
    )
    return DatasetBundle(
        name="custom",
        task="graph_classification",
        examples=[GraphCandidate("g", 0, data)],
        num_classes=2,
        input_dim=2,
        edge_dim=None,
    )


def test_dataset_schema_validation_accepts_and_rejects():
    validate_dataset_bundle(_valid_bundle())

    bad = _valid_bundle()
    bad.examples[0].data.x[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        validate_dataset_bundle(bad)

    bad = _valid_bundle()
    bad.examples[0].data.edge_index[0, 0] = 99
    with pytest.raises(ValueError, match="out of node range"):
        validate_dataset_bundle(bad)

    bad = _valid_bundle()
    bad.examples[0] = GraphCandidate("g", 7, bad.examples[0].data)
    with pytest.raises(ValueError, match="label"):
        validate_dataset_bundle(bad)

    bad = _valid_bundle()
    bad.truth["g"] = {"edge_truth": np.zeros(1, dtype=bool)}
    with pytest.raises(ValueError, match="edge_truth length"):
        validate_dataset_bundle(bad)

    bad = _valid_bundle()
    bad.examples.append(bad.examples[0])
    with pytest.raises(ValueError, match="duplicate"):
        validate_dataset_bundle(bad)


def test_split_spec_validation_and_stable_identity():
    spec = SplitSpec(dataset="custom", train=("a", "b", "c"), validation=("d",), test=("e",))
    shuffled = SplitSpec(
        dataset="custom", train=("c", "a", "b"), validation=("d",), test=("e",)
    )
    assert spec.split_id == shuffled.split_id
    assert spec.counts == {"train": 3, "validation": 1, "test": 1}
    spec.validate_against({"a", "b", "c", "d", "e"})
    with pytest.raises(ValueError):
        spec.validate_against({"a", "b", "c", "d"})
    with pytest.raises(ValueError):
        SplitSpec(dataset="custom", train=("a",), validation=("a",), test=("b",))


# ---------------------------------------------------------------------------
# 5-6. Custom graph and spatial conversion
# ---------------------------------------------------------------------------


def test_custom_graph_conversion(tmp_path, import_data):
    output = _prepare_graph_dataset(tmp_path, import_data)
    manifest = json.loads((output / "prototrim2_manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_examples"] == 6
    assert manifest["num_classes"] == 2
    assert manifest["input_dim"] == 4
    assert manifest["has_rationale_truth"] is True

    bundle = load_dataset(resolve_config(_custom_config(output)))
    assert bundle.name == "custom"
    assert bundle.task == "graph_classification"
    assert [item.graph_id for item in bundle.examples] == [
        f"tiny_{index:02d}" for index in range(6)
    ]
    assert bundle.labels() == [0, 1, 0, 1, 0, 1]
    assert set(bundle.truth) == {item.graph_id for item in bundle.examples}
    assert all("node_truth" in record for record in bundle.truth.values())


def test_custom_spatial_conversion(tmp_path, import_data):
    output = _prepare_spatial_dataset(tmp_path, import_data)
    manifest = json.loads((output / "prototrim2_manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_sections"] == 4
    assert manifest["num_targets"] == 144

    bundle = load_dataset(
        resolve_config(_custom_config(output, task="node_classification", ego_hops=1))
    )
    assert bundle.task == "node_classification"
    assert len(bundle.examples) == 144
    assert bundle.has_slide
    assert len(bundle.coordinates) == 144
    assert bundle.metadata["noise_feature_indices"] == [4, 5]
    for item in bundle.examples:
        assert item.data.target_node_index is not None
        assert item.data.global_node_ids is not None
        assert item.target_node_id is not None
    for graph_id, record in bundle.truth.items():
        data = next(item.data for item in bundle.examples if item.graph_id == graph_id)
        assert record["node_truth"].shape == (int(data.num_nodes),)
        assert "edge_truth" not in record


def test_custom_artifact_sha_is_verified(tmp_path, import_data):
    output = _prepare_graph_dataset(tmp_path, import_data)
    raw = _custom_config(output)
    raw["dataset"]["custom"]["artifact_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_dataset(resolve_config(raw))


def test_prepare_ba2motifs_requires_verified_artifact(tmp_path, prepare_data):
    with pytest.raises(SystemExit, match="BA-2Motifs"):
        prepare_data.prepare_ba2motifs(tmp_path, None)
    bogus = tmp_path / "bogus.pkl"
    bogus.write_bytes(b"not the pinned artifact")
    with pytest.raises(SystemExit, match="not the pinned BA-2Motifs artifact"):
        prepare_data.prepare_ba2motifs(tmp_path, bogus)


def test_prototype_eligibility_requires_k_training_examples_per_class():
    def candidates(counts):
        return [
            GraphCandidate(
                f"c{class_index}_{index}",
                class_index,
                Data(x=torch.ones(2, 2), edge_index=torch.zeros(2, 0, dtype=torch.long)),
            )
            for class_index, count in enumerate(counts)
            for index in range(count)
        ]

    _validate_training_classes(candidates([2, 2]), num_classes=2, k_per_class=2)
    with pytest.raises(ValueError, match="cannot seed"):
        _validate_training_classes(candidates([2, 1]), num_classes=2, k_per_class=2)


@pytest.mark.skipif(not BA2MOTIFS.is_file(), reason="pinned BA-2Motifs artifact not present")
def test_ba2motifs_loader_source_contract():
    config = load_config(ROOT / "configs" / "ba2motifs.yaml")
    bundle = load_dataset(config)
    assert bundle.name == "ba2motifs"
    assert bundle.task == "graph_classification"
    assert len(bundle.examples) == 1000
    assert bundle.num_classes == 2
    assert bundle.input_dim == 10
    assert len(bundle.truth) == 1000


# ---------------------------------------------------------------------------
# 7. Complete CLI experiment on prepared data
# ---------------------------------------------------------------------------


@pytest.mark.cli
def test_cli_experiment_on_prepared_custom_dataset(tmp_path, import_data):
    import yaml

    artifact = _prepare_graph_dataset(tmp_path, import_data)
    config = _custom_config(artifact)
    config["training"].update(iterations_per_epoch=1, batch_size=4, eval_batch_size=8)
    config["outputs"] = {"root": str(tmp_path / "runs")}
    config["reporting"] = {"enabled": True}
    config["run"] = {"purpose": "compute_smoke"}
    config_file = tmp_path / "custom.yaml"
    config_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    split = {
        "train": ["tiny_00", "tiny_02", "tiny_01", "tiny_03"],
        "validation": ["tiny_04"],
        "test": ["tiny_05"],
    }
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps(split), encoding="utf-8")

    executable = Path(sys.executable).parent / "prototrim2"
    assert executable.is_file()
    process = subprocess.run(
        [
            str(executable), "run", "--config", str(config_file),
            "--split", str(split_file), "--cpu-threads", "1", "--no-progress",
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=900,
    )
    assert process.returncode == 0, process.stdout[-12000:]

    dataset_root = tmp_path / "runs" / "custom"
    finished = [
        path for path in dataset_root.iterdir()
        if path.is_dir() and not path.name.endswith(".incomplete")
    ]
    assert len(finished) == 1
    run_dir = finished[0]
    for name in ("checkpoint.pt", "metrics.json", "evaluation.json", "run_manifest.json"):
        assert (run_dir / name).is_file(), name
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    history = json.loads((run_dir / "training_history.json").read_text(encoding="utf-8"))
    assert len(history) == 1 and history[0]["stage"] == "ff"
    assert math.isfinite(history[0]["train_loss"])
    assert math.isfinite(history[0]["validation_ce"])
    assert (run_dir / "figures" / "training.png").is_file()

    # Canonical records survive a serialization round-trip.
    payload = json.loads(
        (run_dir / "extras/example_records.json").read_text(encoding="utf-8")
    )
    assert records_to_payload(records_from_payload(payload)) == payload
