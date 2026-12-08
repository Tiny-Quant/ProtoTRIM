"""Step 5C: frozen Clean Spatial v4 inference parity.

Requires no trainer, records.py, or reporting modules. Reference records are
copied without modification from the archived run's extras/example_records.json.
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
REF = ROOT / "references" / "spatial"
EVAL_BATCH_SIZE = 64  # Original record traversal: 180 examples in 3 batches.


def assert_close(actual, expected, *, atol=1e-5):
    if isinstance(actual, torch.Tensor):
        actual = actual.detach().cpu().numpy()
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=0, atol=atol
    )


def check_edge_rationale(output, index, expected):
    """Unique undirected edges, deterministic masks, and target anchoring."""
    topo = output["topo"]
    count = int(topo.uid_counts[index])
    probs = output["p"][index, :count]
    hard = output["b"][index, :count].detach().cpu().bool().numpy()
    arcs = torch.nonzero(topo.arc_graph == index, as_tuple=False).flatten()
    arc_uid = topo.arc_uid[arcs].detach().cpu().numpy()

    assert count == expected["num_edges"]
    assert_close(probs, expected["edge_probabilities"], atol=1e-4)
    np.testing.assert_array_equal(hard, expected["edge_hard"])
    np.testing.assert_array_equal(arc_uid, expected["arc_uid"])

    target_isolated = output.get("target_isolated_by_example")
    assert target_isolated is not None
    assert bool(target_isolated[index]) == expected["target_isolated"]


def check_feature_rationale(output, index, expected, gene_names):
    """Hard-Concrete feature outputs for the instance or prototype role."""
    feature = output["feature"]
    assert feature is not None, "Feature selector must be active in spatial MM"
    assert expected["feature_state"] == "learned"
    assert expected["num_features"] == 256
    assert len(expected["feature_probabilities"]) == 256
    assert len(expected["feature_hard"]) == 256

    assert_close(
        feature.nonzero_probabilities[index],
        expected["feature_probabilities"],
        atol=1e-4,
    )
    hard = feature.hard_deterministic_gates[index].detach().cpu().bool().numpy()
    np.testing.assert_array_equal(hard, expected["feature_hard"])
    assert_close(feature.expected_l0[index], expected["feature_expected_l0"], atol=1e-4)
    assert int(hard.sum()) == expected["feature_selected_count"]
    assert_close(float(hard.mean()), expected["feature_retained_fraction"], atol=1e-8)
    assert expected["feature_names"] == gene_names


def test_spatial_frozen_checkpoint_inference(monkeypatch):
    monkeypatch.chdir(ROOT)  # Frozen configs use repository-relative paths.
    config = load_config(REF / "config.yaml")
    bundle = load_dataset(config)  # Regenerates the frozen simulation.
    split = json.loads((REF / "split_ids.json").read_text())
    bank_json = json.loads((REF / "prototype_bank.json").read_text())
    golden = json.loads((REF / "example_records.json").read_text())

    assert golden["dataset"] == bundle.name == "spatial_niche_v4_clean"
    assert golden["task"] == bundle.task == "node_classification"
    assert golden["partition"] == "test"
    assert tuple(golden["state"]) == ("learned", "learned")
    assert tuple(golden["feature_state"]) == ("learned", "learned")
    assert golden["split_id"] == split["split_id"]
    assert golden["num_classes"] == bundle.num_classes == 3
    assert golden["k_per_class"] == 4
    assert len(golden["examples"]) == len(split["test"]) == 180
    assert [r["graph_id"] for r in golden["examples"]] == split["test"]
    gene_names = list(bundle.metadata["gene_names"])
    assert len(gene_names) == bundle.input_dim == 256

    lookup = {item.graph_id: item for item in bundle.examples}
    train_ids = set(split["train"])
    train_candidates = [item for item in bundle.examples if item.graph_id in train_ids]
    assert len(train_candidates) == len(train_ids)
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
    assert bool(model.rationale_initialized)
    assert model.task == "node_classification"
    assert model.feature_selection_enabled

    num_batches = 0
    with torch.no_grad():
        for start in range(0, len(test_candidates), EVAL_BATCH_SIZE):
            chunk = test_candidates[start : start + EVAL_BATCH_SIZE]
            for item in chunk:
                item.data.graph_id = item.graph_id
            batch = model._batchify_eval([item.data for item in chunk]).to(model.device)
            detailed = model.forward_detailed(
                batch, state=("learned", "learned"), deterministic=True
            )
            num_batches += 1
            assert detailed["exclusion_mask"] is None
            prediction = detailed["prediction"]
            similarities = detailed["similarities"]
            masks = detailed["mask_outputs"]

            for j, item in enumerate(chunk):
                ref = golden["examples"][start + j]
                assert item.graph_id == ref["graph_id"]
                label = int(batch.y[j])
                assert label == ref["true_label"]
                assert int(prediction.predictions[j]) == ref["predicted_label"]
                assert_close(prediction.class_scores[j], ref["class_scores"])
                assert_close(prediction.probabilities[j], ref["probabilities"], atol=1e-4)
                assert_close(similarities[j], ref["similarities"])
                assert_close(prediction.attribution[j], ref["attribution"])
                assert_close(prediction.weights, ref["weights"])
                assert int(prediction.attribution[j, label].argmax()) == ref["assigned_slot"]
                check_edge_rationale(masks["instance"], j, ref["instance"])
                check_feature_rationale(masks["instance"], j, ref["instance"], gene_names)

            # Prototype rationales are constant across test batches; one comparison suffices.
            if start == 0:
                readouts = task_readout(detailed["prototype_view"], model.task)
                assert len(model.bank.slots) == len(golden["prototypes"]) == 12
                for k, (slot, ref) in enumerate(zip(model.bank.slots, golden["prototypes"])):
                    assert slot.slot_id == ref["slot_id"]
                    assert slot.parent_id == ref["parent_graph_id"]
                    assert slot.class_index == ref["class_index"]
                    assert slot.slot_index == ref["slot_index"]
                    assert slot.source_graph_id == ref["source_graph_id"]
                    assert slot.target_node_id == ref["target_node_id"]
                    assert_close(readouts[k], ref["readout"])
                    check_edge_rationale(masks["prototype"], k, ref["rationale"])
                    check_feature_rationale(masks["prototype"], k, ref["rationale"], gene_names)

    assert num_batches == golden["num_forward_batches"] == 3
