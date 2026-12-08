"""Golden dataset-identity test for the frozen MUTAG run.

Uses the original frozen config and archived dataset/split records. PyG's
TUDataset downloads and processes MUTAG on the first run if data is missing.
"""

import json
from collections import Counter
from pathlib import Path

from prototrim2.config import load_config
from prototrim2.datasets import load_dataset, mutag_content_sha256
from prototrim2.identity import SplitSpec


ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "references" / "mutag"


def test_frozen_mutag_dataset_identity(monkeypatch):
    # The archived dataset root is relative to the repository directory.
    monkeypatch.chdir(ROOT)
    config = load_config(REF / "config.yaml")
    archived = json.loads((REF / "dataset.json").read_text())
    split_payload = json.loads((REF / "split_ids.json").read_text())

    # This calls PyG TUDataset(root="data", name="MUTAG").
    # If missing, TUDataset downloads and processes it automatically.
    bundle = load_dataset(config)

    assert (bundle.name, bundle.task) == (archived["name"], archived["task"])
    assert len(bundle.examples) == archived["num_examples"] == 188
    assert bundle.num_classes == archived["num_classes"] == 2
    assert bundle.input_dim == archived["input_dim"] == 7
    assert bundle.edge_dim == archived["edge_dim"] == 4

    # Hash actual graph tensors (features, edges, labels and ordered graph IDs),
    # not the downloaded ZIP or PyG processed-cache bytes.
    expected_hash = archived["metadata"]["canonical_content_sha256"]
    assert mutag_content_sha256(bundle.examples) == expected_hash
    assert bundle.metadata["canonical_content_sha256"] == expected_hash
    assert config.dataset.content_sha256 == expected_hash

    examples = {item.graph_id: item for item in bundle.examples}
    assert len(examples) == 188
    assert set(examples) == {f"mutag_{i:04d}" for i in range(188)}
    assert Counter(item.label for item in bundle.examples) == {0: 63, 1: 125}

    for item in bundle.examples:
        assert item.data.x.ndim == 2 and item.data.x.size(1) == 7
        assert item.data.edge_index.ndim == 2 and item.data.edge_index.size(0) == 2
        assert item.data.edge_attr.ndim == 2 and item.data.edge_attr.size(1) == 4
        assert item.data.edge_attr.size(0) == item.data.edge_index.size(1)

    split = SplitSpec.from_payload(split_payload)
    split.validate_against(set(examples))
    assert set(split.train) | set(split.validation) | set(split.test) == set(examples)
    assert split.to_payload() == split_payload
    assert split.dataset == bundle.name
    assert split.counts == {"train": 132, "validation": 28, "test": 28}

    # Check the archived class balance within every fixed partition.
    for partition in ("train", "validation", "test"):
        ids = getattr(split, partition)
        actual_counts = Counter(examples[graph_id].label for graph_id in ids)
        expected_counts = {
            int(name.removeprefix("class_")): count
            for name, count in archived["split_strata"][partition].items()
        }
        assert actual_counts == expected_counts
