import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from prototrim2.config import (
    AggregationConfig,
    EncoderConfig,
    FeatureSelectionConfig,
    ModelConfig,
    PrototypesConfig,
    PrototypeSelectionConfig,
    RationaleEncoderConfig,
    SimilarityConfig,
)
from prototrim2.model_six_step import ProtoTRIM2
from prototrim2.selection import GraphCandidate
from prototrim2.similarity.embedding import task_readout


def _graph(graph_id: str, label: int, shift: float = 0.0, *, rooted=False) -> Data:
    """Three-node undirected path, represented as four directed PyG arcs."""
    x = torch.tensor(
        [[1.0 + shift, 0.2, 0.1],
         [0.4, 1.0 + shift, 0.3],
         [0.2, 0.5, 1.0 + shift]],
        dtype=torch.float32,
    )
    fields = dict(
        x=x,
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long),
        y=torch.tensor([label], dtype=torch.long),
        graph_id=graph_id,
    )
    if rooted:
        fields["target_node_index"] = torch.tensor([1], dtype=torch.long)
    return Data(**fields)


def _setup(*, rooted=False, feature_selection=False, self_match="excluded_at_train"):
    """Fresh two-class model with two parents per class (four slots)."""
    torch.manual_seed(12)
    task = "node_classification" if rooted else "graph_classification"
    config = ModelConfig(
        task=task,
        context_encoder=EncoderConfig(type="gin", hidden_dim=8, num_layers=2),
        rationale_encoder=RationaleEncoderConfig(type="gin", hidden_dim=8, num_layers=2),
        prototypes=PrototypesConfig(
            k_per_class=2,
            selection=PrototypeSelectionConfig(strategy="random", seed=7),
            self_match=self_match,
        ),
        similarity=SimilarityConfig(type="cosine"),
        aggregation=AggregationConfig(type="nonnegative"),
        feature_selection=FeatureSelectionConfig(enabled=feature_selection),
    )
    model = ProtoTRIM2(input_dim=3, num_classes=2, edge_dim=None, config=config)
    candidates = [
        GraphCandidate("g0a", 0, _graph("g0a", 0, 0.0, rooted=rooted)),
        GraphCandidate("g0b", 0, _graph("g0b", 0, 0.4, rooted=rooted)),
        GraphCandidate("g1a", 1, _graph("g1a", 1, 0.8, rooted=rooted)),
        GraphCandidate("g1b", 1, _graph("g1b", 1, 1.2, rooted=rooted)),
    ]
    model.initialize_prototypes(candidates, training_ids={c.graph_id for c in candidates})
    batch = Batch.from_data_list([candidates[0].data, candidates[2].data])
    return model, batch, candidates


def test_step_1_prototype_bank_has_class_matched_real_parents():
    model, _, candidates = _setup()
    lookup = {c.graph_id: c for c in candidates}
    assert len(model.bank.slots) == 4
    assert model.bank.slot_classes == (0, 0, 1, 1)
    assert len(set(model.bank.parent_ids)) == 4
    for slot in model.bank.slots:
        assert lookup[slot.parent_id].label == slot.class_index
        assert slot.parent is lookup[slot.parent_id].data


def test_steps_2_5_6_full_context_similarity_and_classification_equations():
    model, batch, _ = _setup()
    model.eval()
    with torch.no_grad():
        out = model.forward_detailed(batch, state=("full", "full"), deterministic=True)

    # Step 2: both roles are represented by full-context embeddings.
    assert out["state"] == ("full", "full")
    assert not out["instance_mask_active"] and not out["prototype_mask_active"]
    assert out["instance_encoding"].node_embeddings.shape[0] == 2
    assert out["prototype_encoding"].node_embeddings.shape[0] == 4

    # Step 5: s_ick = cos(z_i, z_ck), in class-major prototype order.
    z_i = task_readout(out["instance_view"], "graph_classification")
    z_p = task_readout(out["prototype_view"], "graph_classification")
    # Independently calculate cosine rather than calling the geometry again.
    zi_unit = z_i / z_i.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    zp_unit = z_p / z_p.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    expected_similarity = (zi_unit @ zp_unit.T).reshape(2, 2, 2)
    torch.testing.assert_close(out["similarities"], expected_similarity)
    torch.testing.assert_close(out["distances"], 1.0 - expected_similarity)

    # Step 6: S_ic = bias_c + sum_k softplus(alpha_ck) * s_ick.
    predictor = model.predictor
    weights = F.softplus(predictor.alpha)
    expected_scores = (weights[None] * expected_similarity).sum(-1) + predictor.bias
    prediction = out["prediction"]
    torch.testing.assert_close(prediction.class_scores, expected_scores)
    torch.testing.assert_close(prediction.probabilities, torch.softmax(expected_scores, -1))
    torch.testing.assert_close(prediction.attribution.sum(-1) + predictor.bias, expected_scores)
    assert torch.equal(prediction.predictions, expected_scores.argmax(-1))
    assert out["similarities"].shape == (2, 2, 2)


@pytest.mark.parametrize("state", [
    ("full", "full"),
    ("learned", "full"),
    ("full", "learned"),
    ("learned", "learned"),
])
def test_steps_3_4_state_controls_independent_masking_and_reencoding(state):
    model, batch, _ = _setup()
    model.eval()
    with torch.no_grad():
        out = model.forward_detailed(batch, state=state, deterministic=True)
    for role, mode, expected_graphs in (
        ("instance", state[0], 2),
        ("prototype", state[1], 4),
    ):
        active = mode == "learned"
        assert out[f"{role}_mask_active"] == active
        assert out["mask_outputs"][role]["active"] == active
        assert out[f"{role}_encoding"].node_embeddings.size(0) == expected_graphs
        if active:
            m = out["mask_outputs"][role]
            assert m["b"].shape == m["valid_e"].shape
            assert not bool((m["b"].bool() & ~m["valid_e"]).any())
            # Graph task: each rationale retains at least one undirected edge.
            assert bool((m["b"].sum(-1) >= 1).all())
        else:
            assert out["mask_outputs"][role]["feature"] is None
    assert out["prediction"].class_scores.shape == (2, 2)


def test_steps_3_4_fixed_edge_masks_create_literal_subgraphs():
    model, batch, _ = _setup()
    model.eval()
    with torch.no_grad():
        initial = model.forward_detailed(
            batch, state=("learned", "learned"), deterministic=True
        )
        overrides = {}
        for role in ("instance", "prototype"):
            valid = initial["mask_outputs"][role]["valid_e"]
            chosen = torch.zeros_like(valid)
            for graph_idx in range(valid.size(0)):
                first = torch.nonzero(valid[graph_idx], as_tuple=False)[0, 0]
                chosen[graph_idx, first] = True
            overrides[role] = chosen
        out = model.forward_detailed(
            batch, state=("learned", "learned"), deterministic=True,
            mask_override=overrides,
        )

    for role, graphs in (("instance", 2), ("prototype", 4)):
        mask = out["mask_outputs"][role]
        rationale = out[f"{role}_batch"]
        assert torch.equal(mask["b"].bool(), overrides[role].bool())
        # One retained undirected edge per path = 2 directed arcs, 2 nodes.
        assert int(rationale.edge_index.size(1)) == 2 * graphs
        assert int(rationale.x.size(0)) == 2 * graphs
        for subgraph in rationale.to_data_list():
            assert subgraph.num_nodes == 2
            assert subgraph.edge_index.size(1) == 2


def test_step_6_self_match_exclusion_removes_only_own_prototype_contribution():
    model, batch, _ = _setup()
    model.train()
    with torch.no_grad():
        out = model.forward_detailed(batch, state=("full", "full"), deterministic=True)
    excluded = out["exclusion_mask"]
    assert excluded.shape == (2, 2, 2)
    expected = torch.tensor([
        [[parent_id == graph_id for parent_id in model.bank.parent_ids[:2]],
         [parent_id == graph_id for parent_id in model.bank.parent_ids[2:]]]
        for graph_id in ["g0a", "g1a"]
    ], dtype=torch.bool)
    assert torch.equal(excluded, expected)
    assert torch.all(out["prediction"].attribution[excluded] == 0)
    assert torch.isfinite(out["similarities"]).all()  # no -inf sentinels
    model.eval()
    assert model.self_match_exclusion(batch) is None


def test_first_masked_stage_copies_context_encoder_once():
    model, _, _ = _setup()
    assert not bool(model.rationale_initialized)
    model.ensure_rationale_initialized("mf")
    assert bool(model.rationale_initialized)
    source = model.context_encoder.encoder.state_dict()
    rationale = model.rationale_encoder.state_dict()
    for name in source:
        torch.testing.assert_close(source[name], rationale[name], rtol=0, atol=0)
    # A later call must not overwrite a rationale encoder that has been trained.
    with torch.no_grad():
        p = next(model.rationale_encoder.parameters())
        p.add_(0.125)
        after_first = p.clone()
    assert model.ensure_rationale_initialized("mm") is None
    torch.testing.assert_close(next(model.rationale_encoder.parameters()), after_first)


def test_joint_training_backward_reaches_both_maskers_and_predictor():
    model, batch, _ = _setup()
    model.train()
    out = model.forward_detailed(
        batch, state=("learned", "learned"),
        generator=torch.Generator().manual_seed(99),
    )
    # The actual training objective combines CE with edge-retention penalties.
    ce = F.cross_entropy(out["prediction"].class_scores, batch.y.long())
    mass_i = out["mask_outputs"]["instance"]["rho_p"].mean()
    mass_p = out["mask_outputs"]["prototype"]["rho_p"].mean()
    objective = ce + 0.2 * (mass_i + mass_p)
    objective.backward()

    for component in (model.instance_masker, model.prototype_masker, model.predictor):
        grads = [p.grad for p in component.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0
    assert all(torch.isfinite(t).all() for t in (ce, mass_i, mass_p))


def test_rooted_feature_gates_and_target_indicator_survive_rationale_extraction():
    model, batch, _ = _setup(rooted=True, feature_selection=True)
    # Force exactly one gene off, so the test proves masking rather than
    # merely checking the default (nearly all-on) initialization.
    with torch.no_grad():
        model.feature_selector.scorer.weight.zero_()
        model.feature_selector.scorer.bias.copy_(torch.tensor([10.0, -10.0, 10.0]))
    model.eval()
    with torch.no_grad():
        out = model.forward_detailed(batch, state=("learned", "learned"), deterministic=True)

    for role, count in (("instance", 2), ("prototype", 4)):
        feature = out["mask_outputs"][role]["feature"]
        assert feature is not None
        gates = feature.hard_deterministic_gates
        assert gates.shape == (count, 3)
        assert torch.equal(
            gates.bool(), torch.tensor([[True, False, True]]).expand(count, 3)
        )
        rationale = out[f"{role}_batch"]
        assert rationale.x.size(1) == 4  # 3 raw features + 1 unmasked root indicator
        for g, subgraph in enumerate(rationale.to_data_list()):
            assert subgraph.x[:, 3].sum().item() == pytest.approx(1.0)
            assert torch.equal(subgraph.x[:, 3].nonzero().flatten(),
                               subgraph.target_node_index.flatten())
            # A gene with gate zero is zero at every retained node.
            assert bool((subgraph.x[:, :3][:, gates[g] == 0] == 0).all())


def test_forward_returns_same_prediction_object_contract():
    model, batch, _ = _setup()
    model.eval()
    with torch.no_grad():
        direct = model(batch, state=("full", "full"), deterministic=True)
        detailed = model.forward_detailed(batch, state=("full", "full"), deterministic=True)
    torch.testing.assert_close(direct.class_scores, detailed["prediction"].class_scores)
    torch.testing.assert_close(direct.probabilities, detailed["prediction"].probabilities)
    assert torch.equal(direct.predictions, detailed["prediction"].predictions)
