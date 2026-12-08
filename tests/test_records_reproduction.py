import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from prototrim2.config import load_config
from prototrim2.datasets import load_dataset
from prototrim2.model_six_step import ProtoTRIM2
from prototrim2.records import (
    collapse_arc_truth,
    collect_run_records,
    records_from_payload,
    records_to_payload,
)
from prototrim2.stages import load_stage_specs

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("ba2motifs", "mutag", "spatial")


def assert_same_payload(actual, expected, path="root"):
    """Compare all recorded fields, allowing only numeric roundoff."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_same_payload(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), path
        assert len(actual) == len(expected), path
        for index, (a, e) in enumerate(zip(actual, expected)):
            assert_same_payload(a, e, f"{path}[{index}]")
    elif isinstance(expected, bool) or expected is None or isinstance(expected, (str, int)):
        assert actual == expected, (path, actual, expected)
    elif isinstance(expected, float):
        assert isinstance(actual, (int, float)), path
        if math.isnan(expected):
            assert math.isnan(actual), path
        else:
            tolerance = 1e-4 if any(
                name in path for name in (
                    "probabilities", "feature_expected_l0",
                )
            ) else 1e-5
            assert math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance), (
                path, actual, expected
            )
    else:
        raise AssertionError(f"Unexpected payload type at {path}: {type(expected)}")


def test_collapse_arc_truth_uses_undirected_or():
    # Two reciprocal arcs for each of two undirected edges.
    truth = np.array([False, True, False, True])
    arc_uid = np.array([0, 0, 1, 1])
    np.testing.assert_array_equal(
        collapse_arc_truth(truth, arc_uid, num_unique=2),
        np.array([True, True]),
    )


@pytest.mark.parametrize("dataset", DATASETS)
def test_archived_records_roundtrip(dataset):
    """Reading then serializing an archived RunRecords loses no information."""
    payload = json.loads((ROOT / "references" / dataset / "example_records.json").read_text())
    records = records_from_payload(payload)
    assert records_to_payload(records) == payload
    assert len({example.graph_id for example in records.examples}) == len(records.examples)
    assert len(records.prototypes) == records.num_classes * records.k_per_class


@pytest.mark.parametrize("dataset", DATASETS)
def test_collect_records_matches_archived_outputs(dataset, monkeypatch):
    """One fresh deterministic model traversal reproduces every record field."""
    monkeypatch.chdir(ROOT)  # Frozen configs use project-relative data paths.
    ref = ROOT / "references" / dataset
    golden = json.loads((ref / "example_records.json").read_text())
    split = json.loads((ref / "split_ids.json").read_text())
    config = load_config(ref / "config.yaml")
    bundle = load_dataset(config)

    lookup = {candidate.graph_id: candidate for candidate in bundle.examples}
    train_ids = set(split["train"])
    training = [item for item in bundle.examples if item.graph_id in train_ids]
    testing = [lookup[graph_id] for graph_id in split["test"]]

    model = ProtoTRIM2(
        input_dim=bundle.input_dim,
        edge_dim=bundle.edge_dim,
        num_classes=bundle.num_classes,
        config=config.model,
    )
    model.initialize_prototypes(training, training_ids=train_ids)
    state = torch.load(ref / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.load_bank_payload(json.loads((ref / "prototype_bank.json").read_text()))
    model.configure_stage(load_stage_specs(config)[-1])
    model.eval()

    records = collect_run_records(
        model,
        bundle,
        testing,
        partition="test",
        run_id=golden["run_id"],
        split_id=golden["split_id"],
        experiment_signature=golden["experiment_signature"],
        training_seed=golden["training_seed"],
        batch_size=64,
        progress=False,
    )
    actual = json.loads(json.dumps(records_to_payload(records)))
    assert_same_payload(actual, golden)
