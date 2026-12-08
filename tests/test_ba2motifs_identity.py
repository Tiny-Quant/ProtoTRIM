"""Identity regression test for the frozen BA-2Motifs experiment."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from prototrim2.config import load_config
from prototrim2.datasets import load_dataset
from prototrim2.identity import SplitSpec


ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "references" / "ba2motifs"


def test_frozen_ba2motifs_dataset_identity(monkeypatch):
    # The archived config uses a path relative to the repository root.
    monkeypatch.chdir(ROOT)
    config = load_config(REF / "config.yaml")
    archived = json.loads((REF / "dataset.json").read_text())
    split_payload = json.loads((REF / "split_ids.json").read_text())

    # Verify the exact original input bytes, not merely the dataset name.
    artifact = ROOT / config.dataset.ba2motifs.artifact_path
    assert artifact.is_file(), f"Missing canonical BA-2Motifs file: {artifact}"
    expected_sha = archived["metadata"]["artifact"]["sha256"]
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == expected_sha

    bundle = load_dataset(config)
    assert (bundle.name, bundle.task) == (archived["name"], archived["task"])
    assert bundle.num_classes == archived["num_classes"] == 2
    assert bundle.input_dim == archived["input_dim"] == 10
    assert len(bundle.examples) == archived["num_examples"] == 1000
    assert bundle.metadata["class_names"] == archived["metadata"]["class_names"]
    assert bundle.metadata["motif_self_loops"] == archived["metadata"]["motif_self_loops"]
    assert bundle.metadata["artifact"]["sha256"] == expected_sha

    graph_ids = {example.graph_id for example in bundle.examples}
    assert len(graph_ids) == len(bundle.examples)
    assert Counter(example.label for example in bundle.examples) == {0: 500, 1: 500}

    # Confirm ground-truth motif masks remain attached to every graph ID.
    assert set(bundle.truth) == graph_ids
    for example in bundle.examples:
        assert example.data.x.shape == (25, 10)
        assert bundle.truth[example.graph_id]["node_truth"].sum() == 5
        assert len(bundle.truth[example.graph_id]["edge_truth"]) == example.data.edge_index.shape[1]

    split = SplitSpec.from_payload(split_payload)
    split.validate_against(graph_ids)
    assert set(split.train) | set(split.validation) | set(split.test) == graph_ids
    assert split.to_payload() == split_payload
    assert split.dataset == bundle.name
    assert split.counts == {"train": 700, "validation": 150, "test": 150}
