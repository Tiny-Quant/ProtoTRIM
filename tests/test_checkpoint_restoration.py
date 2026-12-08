"""Restore each archived ProtoTRIM2 checkpoint and its prototype bank.

This test verifies checkpoint/model compatibility and the identity of prototype
parents. It does NOT check prediction or rationale equivalence; that is Step 5.
"""

import json
from pathlib import Path

import pytest
import torch

from prototrim2.config import load_config
from prototrim2.datasets import load_dataset
from prototrim2.model_six_step import ProtoTRIM2

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "dataset_name,expected_tensors,expected_slots",
    [
        ("ba2motifs", 132, 8),
        ("mutag", 132, 8),
        ("spatial", 82, 12),
    ],
)
def test_checkpoint_and_prototype_bank_restore(
    monkeypatch, dataset_name, expected_tensors, expected_slots
):
    # The frozen configurations have project-root-relative dataset paths.
    monkeypatch.chdir(ROOT)
    ref = ROOT / "references" / dataset_name
    cfg = load_config(ref / "config.yaml")
    bundle = load_dataset(cfg)
    splits = json.loads((ref / "split_ids.json").read_text())
    bank_payload = json.loads((ref / "prototype_bank.json").read_text())

    training_ids = set(splits["train"])
    candidates = [
        candidate for candidate in bundle.examples
        if candidate.graph_id in training_ids
    ]
    assert len(candidates) == len(training_ids), "Some training IDs are missing"

    model = ProtoTRIM2(
        input_dim=bundle.input_dim,
        edge_dim=bundle.edge_dim,
        num_classes=bundle.num_classes,
        config=cfg.model,
    )
    model.initialize_prototypes(candidates, training_ids=training_ids)

    # The archived .pt files are raw model state_dicts (not snapshot payloads).
    state = torch.load(ref / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert len(state) == expected_tensors
    model.load_state_dict(state, strict=True)
    model.load_bank_payload(bank_payload)
    model.eval()

    assert all(torch.equal(model.state_dict()[key], value) for key, value in state.items())
    assert model.bank is not None
    assert len(model.bank.slots) == expected_slots

    archived_ids = tuple(slot["parent_graph_id"] for slot in bank_payload["slots"])
    assert model.bank.parent_ids == archived_ids

    label_by_id = {candidate.graph_id: candidate.label for candidate in candidates}
    for slot in model.bank.slots:
        assert slot.parent_id in training_ids
        assert slot.class_index == label_by_id[slot.parent_id]
        assert slot.parent is next(
            candidate.data for candidate in candidates
            if candidate.graph_id == slot.parent_id
        )

    assert model.get_bank_payload() == bank_payload
