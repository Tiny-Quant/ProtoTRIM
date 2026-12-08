"""Step 5B: compare clean ProtoTRIM2 inference to the archived MUTAG run.

No training, records.py, runner.py, or reporting imports are required.
Expected records are from the immutable original run's extras/example_records.json.
"""
import json
from pathlib import Path

import numpy as np
import torch

from prototrim2.config import load_config
from prototrim2.datasets import load_dataset
from prototrim2.model_six_step import ProtoTRIM2
from prototrim2.similarity.embedding import task_readout

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "references" / "mutag"
EVAL_BATCH_SIZE = 64  # All 28 archived MUTAG test examples fit in one batch.


def assert_close(actual, expected, *, atol=1e-5):
    np.testing.assert_allclose(
        torch.as_tensor(actual).detach().cpu().numpy()
        if isinstance(actual, torch.Tensor) else np.asarray(actual),
        np.asarray(expected), rtol=0, atol=atol,
    )


def check_edge_rationale(output, index, expected):
    """Compare unique-undirected-edge masks, not duplicated directed-arc gates."""
    topo = output["topo"]
    count = int(topo.uid_counts[index])
    actual_p = output["p"][index, :count].detach().cpu()
    actual_hard = output["b"][index, :count].detach().cpu().bool().numpy()
    arcs = torch.nonzero(topo.arc_graph == index, as_tuple=False).flatten()
    actual_arc_uid = topo.arc_uid[arcs].detach().cpu().numpy()

    assert count == expected["num_edges"]
    assert_close(actual_p, expected["edge_probabilities"], atol=1e-4)
    np.testing.assert_array_equal(actual_hard, expected["edge_hard"])
    np.testing.assert_array_equal(actual_arc_uid, expected["arc_uid"])


def test_mutag_frozen_checkpoint_inference(monkeypatch):
    monkeypatch.chdir(ROOT)  # The archived data paths are relative to the repo root.
    config = load_config(REF / "config.yaml")
    bundle = load_dataset(config)
    split = json.loads((REF / "split_ids.json").read_text())
    bank_json = json.loads((REF / "prototype_bank.json").read_text())
    golden = json.loads((REF / "example_records.json").read_text())

    assert golden["dataset"] == "mutag"
    assert golden["task"] == "graph_classification"
    assert golden["partition"] == "test"
    assert tuple(golden["state"]) == ("learned", "learned")
    assert tuple(golden["feature_state"]) == ("full", "full")
    assert golden["split_id"] == split["split_id"]
    assert len(golden["examples"]) == len(split["test"]) == 28
    assert [r["graph_id"] for r in golden["examples"]] == split["test"]

    lookup = {item.graph_id: item for item in bundle.examples}
    train_ids = set(split["train"])
    train_candidates = [item for item in bundle.examples if item.graph_id in train_ids]
    test_candidates = [lookup[gid] for gid in split["test"]]

    model = ProtoTRIM2(
        input_dim=bundle.input_dim,
        edge_dim=bundle.edge_dim,
        num_classes=bundle.num_classes,
        config=config.model,
    )
    model.initialize_prototypes(train_candidates, training_ids=train_ids)
    state_dict = torch.load(REF / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.load_bank_payload(bank_json)
    model.eval()
    assert bool(model.rationale_initialized), "Archived rationale encoder should be initialized"

    expected_examples = golden["examples"]
    expected_prototypes = golden["prototypes"]
    n_batches = 0
    with torch.no_grad():
        for start in range(0, len(test_candidates), EVAL_BATCH_SIZE):
            chunk = test_candidates[start:start + EVAL_BATCH_SIZE]
            for item in chunk:
                item.data.graph_id = item.graph_id
            batch = model._batchify_eval([item.data for item in chunk]).to(model.device)
            details = model.forward_detailed(
                batch, state=("learned", "learned"), deterministic=True
            )
            n_batches += 1
            assert details["exclusion_mask"] is None
            prediction = details["prediction"]
            similarities = details["similarities"]
            masks = details["mask_outputs"]

            for j, item in enumerate(chunk):
                reference = expected_examples[start + j]
                assert item.graph_id == reference["graph_id"]
                label = int(batch.y[j])
                assert label == reference["true_label"]
                assert int(prediction.predictions[j]) == reference["predicted_label"]
                assert_close(prediction.class_scores[j], reference["class_scores"])
                assert_close(prediction.probabilities[j], reference["probabilities"], atol=1e-4)
                assert_close(similarities[j], reference["similarities"])
                assert_close(prediction.attribution[j], reference["attribution"])
                assert_close(prediction.weights, reference["weights"])
                assert (
                    int(prediction.attribution[j, label].argmax())
                    == reference["assigned_slot"]
                )
                check_edge_rationale(masks["instance"], j, reference["instance"])

            # Prototype parent readouts and masks are independent of test examples.
            # One full-batch verification is sufficient.
            if start == 0:
                readouts = task_readout(details["prototype_view"], model.task)
                assert len(model.bank.slots) == len(expected_prototypes) == 8
                for k, (slot, reference) in enumerate(zip(model.bank.slots, expected_prototypes)):
                    assert slot.slot_id == reference["slot_id"]
                    assert slot.parent_id == reference["parent_graph_id"]
                    assert_close(readouts[k], reference["readout"])
                    check_edge_rationale(masks["prototype"], k, reference["rationale"])

    assert n_batches == golden["num_forward_batches"] == 1
