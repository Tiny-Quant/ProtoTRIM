"""Golden data-identity test for the frozen Clean Spatial v4 run."""

import json
from pathlib import Path

from prototrim2.config import load_config
from prototrim2.datasets import load_dataset
from prototrim2.identity import SplitSpec


ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "references" / "spatial"


def test_frozen_spatial_dataset_identity():
    config = load_config(REF / "config.yaml")
    bundle = load_dataset(config)  # deterministically regenerates sections

    archived = json.loads((REF / "dataset.json").read_text())
    split_payload = json.loads((REF / "split_ids.json").read_text())
    split = SplitSpec.from_payload(split_payload)

    # Dataset schema and size
    assert bundle.name == archived["name"]
    assert bundle.task == archived["task"]
    assert bundle.num_classes == archived["num_classes"]
    assert bundle.input_dim == archived["input_dim"]
    assert len(bundle.examples) == archived["num_examples"]

    # Simulation inputs and individual generated section contents
    assert bundle.metadata["simulation_config"] == archived["metadata"]["simulation_config"]
    assert bundle.metadata["section_hashes"] == archived["metadata"]["section_hashes"]

    # Exactly the same example IDs and frozen split partitions
    known_ids = {example.graph_id for example in bundle.examples}
    assert len(known_ids) == len(bundle.examples)
    split.validate_against(known_ids)
    assert set(split.train) | set(split.validation) | set(split.test) == known_ids
    assert split.split_id == split_payload["split_id"]
    assert split.dataset == bundle.name
    assert split.counts == split_payload["counts"]
