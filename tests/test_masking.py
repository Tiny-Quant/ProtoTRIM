from __future__ import annotations

import math

import pytest
import torch
from torch_geometric.data import Batch, Data

from prototrim2.model.masking import (
    EdgeMasker,
    EdgeTopologyCache,
    _graph_edge_topology,
    arc_gates_from_undirected,
    build_batch_topology,
    build_rationale_batch,
    deterministic_membership,
    edge_representations,
    empty_graph_fallback,
    endpoint_membership,
    gumbel_sigmoid_sample,
    logistic_noise,
    mass_matched_topk_mask,
    pool_selected_nodes,
    rationale_geodesic_cost,
    role_node_mass,
    target_anchor_diagnostics,
    target_reachability,
)


def make_graphs() -> tuple[Data, Data]:
    """Graph a: 0--1--2, isolated 3. Graph b: 0--1."""
    a = Data(
        x=torch.tensor([[1., 2.], [3., 5.], [6., 9.], [10., 11.]]),
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
        edge_attr=torch.tensor([[0.], [1.], [2.], [3.]]),
        y=torch.tensor([0]),
        graph_id="a",
        candidate_ordinal=torch.tensor([17]),
    )
    b = Data(
        x=torch.tensor([[10., 0.], [0., 10.]]),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        edge_attr=torch.tensor([[10.], [11.]]),
        y=torch.tensor([1]),
        graph_id="b",
        candidate_ordinal=torch.tensor([18]),
    )
    return a, b


@pytest.fixture
def small_batch() -> Batch:
    return Batch.from_data_list(list(make_graphs()))


@pytest.fixture
def small_topology(small_batch):
    return build_batch_topology(EdgeTopologyCache(), ["a", "b"], small_batch)


# --- Undirected edge identities and caching ---------------------------------


def test_undirected_edge_ids_share_both_arc_directions():
    arcs = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    uid, endpoints, count = _graph_edge_topology(arcs)
    assert count == 2
    assert uid.tolist() == [0, 0, 1, 1]
    assert endpoints.tolist() == [[0, 1], [1, 2]]


def test_undirected_edge_ids_follow_first_occurrence_and_self_loops():
    arcs = torch.tensor([[2, 1, 0, 0, 1, 2], [2, 0, 1, 1, 0, 2]])
    uid, endpoints, count = _graph_edge_topology(arcs)
    assert count == 2
    assert uid.tolist() == [0, 1, 1, 1, 1, 0]
    assert endpoints.tolist() == [[2, 2], [0, 1]]


def test_empty_graph_edge_topology():
    uid, endpoints, count = _graph_edge_topology(torch.empty(2, 0, dtype=torch.long))
    assert count == 0
    assert uid.shape == (0,)
    assert endpoints.shape == (0, 2)


def test_topology_cache_requires_precomputation():
    cache = EdgeTopologyCache()
    with pytest.raises(KeyError, match="not precomputed"):
        cache.get_precomputed("missing")
    a, _ = make_graphs()
    cache.precompute("a", a.edge_index)
    first = cache.get_precomputed("a")
    second = cache.get("a", a.edge_index)
    assert first is second


def test_batch_topology_has_local_ids_and_correct_graph_membership(small_topology):
    t = small_topology
    assert t.uid_counts.tolist() == [2, 1]
    assert t.num_undirected_max == 2
    assert t.arc_uid.tolist() == [0, 0, 1, 1, 0, 0]
    assert t.arc_graph.tolist() == [0, 0, 0, 0, 1, 1]
    assert t.uid_graph.tolist() == [0, 0, 1]
    assert t.uid_local.tolist() == [0, 1, 0]
    assert t.uid_src_local.tolist() == [0, 1, 0]
    assert t.uid_dst_local.tolist() == [1, 2, 1]
    assert t.uid_counts.device.type == "cpu"


def test_precomputed_and_uncached_batch_topology_agree(small_batch):
    uncached = build_batch_topology(EdgeTopologyCache(), ["a", "b"], small_batch)
    cache = EdgeTopologyCache()
    a, b = make_graphs()
    cache.precompute("a", a.edge_index)
    cache.precompute("b", b.edge_index)
    cached = build_batch_topology(cache, ["a", "b"], small_batch)
    for name in (
        "arc_uid", "arc_graph", "uid_graph", "uid_local", "uid_src_local",
        "uid_dst_local", "uid_counts",
    ):
        torch.testing.assert_close(getattr(cached, name), getattr(uncached, name))
    assert cached.num_undirected_max == uncached.num_undirected_max


# --- Binary-Concrete / straight-through semantics ----------------------------


def test_logistic_noise_is_seed_reproducible_and_matches_formula():
    reference = torch.zeros((2, 3), dtype=torch.float64)
    g_noise = torch.Generator().manual_seed(31)
    g_uniform = torch.Generator().manual_seed(31)
    actual = logistic_noise(reference, generator=g_noise)
    u = torch.empty_like(reference).uniform_(1e-10, 1.0 - 1e-10, generator=g_uniform)
    expected = torch.log(u) - torch.log1p(-u)
    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(actual).all()


def test_gumbel_sigmoid_sample_matches_seeded_manual_equation():
    logits = torch.tensor([-2.0, 0.3, 1.7], dtype=torch.float64)
    a = torch.Generator().manual_seed(11)
    b = torch.Generator().manual_seed(11)
    y, hard, st = gumbel_sigmoid_sample(logits, tau=0.7, generator=a)
    noise = logistic_noise(logits, generator=b)
    expected_y = torch.sigmoid((logits + noise) / 0.7)
    torch.testing.assert_close(y, expected_y)
    torch.testing.assert_close(hard, (expected_y > 0.5).to(expected_y.dtype))
    torch.testing.assert_close(st, hard)  # forward path is exactly hard
    assert set(hard.tolist()) <= {0.0, 1.0}


@pytest.mark.parametrize("tau", [0.0, -0.1])
def test_gumbel_sigmoid_rejects_nonpositive_temperature(tau):
    with pytest.raises(ValueError, match="positive"):
        gumbel_sigmoid_sample(torch.tensor([0.0]), tau=tau)


def test_straight_through_forward_hard_backward_soft():
    logits = torch.tensor([0.2, -0.4], dtype=torch.float64, requires_grad=True)
    y, hard, st = gumbel_sigmoid_sample(
        logits, tau=1.25, generator=torch.Generator().manual_seed(9)
    )
    (st * torch.tensor([2., 3.], dtype=torch.float64)).sum().backward()
    expected_grad = torch.tensor([2., 3.], dtype=torch.float64) * y.detach() * (1 - y.detach()) / 1.25
    torch.testing.assert_close(st.detach(), hard)
    torch.testing.assert_close(logits.grad, expected_grad)


def test_deterministic_membership_has_strict_zero_threshold():
    logits = torch.tensor([-10., 0., 10.], dtype=torch.float64)
    torch.testing.assert_close(
        deterministic_membership(logits),
        torch.tensor([0., 0., 1.], dtype=torch.float64),
    )


# --- Hard rationale edge selection -------------------------------------------


def test_mass_matched_topk_rounds_expected_mass_and_masks_padding():
    p = torch.tensor([[0.10, 0.65, 0.65, 0.80], [0.90, 0.10, 0.99, 0.99]])
    valid = torch.tensor([[True, True, True, True], [True, True, False, False]])
    # Row 0: sum 2.20 -> k=2; row 1: sum 1.00 -> k=1.
    selected = mass_matched_topk_mask(p, valid)
    assert selected.tolist() == [[False, True, False, True], [True, False, False, False]]


def test_mass_matched_topk_breaks_ties_by_lowest_uid():
    p = torch.tensor([[0.5, 0.5, 0., 0.]])
    valid = torch.ones_like(p, dtype=torch.bool)
    # Sum 1.0 -> k=1; equal scores select edge 0, not edge 1.
    assert mass_matched_topk_mask(p, valid).tolist() == [[True, False, False, False]]


def test_mass_matched_topk_graph_vs_node_minimum():
    p = torch.zeros((1, 3))
    valid = torch.tensor([[True, True, False]])
    assert mass_matched_topk_mask(p, valid, min_edges=1).tolist() == [[True, False, False]]
    assert not mass_matched_topk_mask(p, valid, min_edges=0).any()


def test_mass_matched_topk_all_invalid_stays_empty():
    p = torch.ones((1, 3))
    valid = torch.zeros_like(p, dtype=torch.bool)
    assert not mass_matched_topk_mask(p, valid).any()


@pytest.mark.parametrize("min_edges", [-1, 2])
def test_mass_matched_topk_rejects_unknown_minimum(min_edges):
    p = torch.ones((1, 2))
    with pytest.raises(ValueError, match="min_edges"):
        mass_matched_topk_mask(p, torch.ones_like(p, dtype=torch.bool), min_edges=min_edges)


def test_mass_matched_topk_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="share a shape"):
        mass_matched_topk_mask(torch.ones(1, 2), torch.ones(1, 3, dtype=torch.bool))


def test_empty_graph_fallback_uses_highest_valid_logit_only():
    hard = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]])
    logits = torch.tensor([[0.5, 10., 1.], [-1., 2., 3.], [5., 4., 3.]])
    valid = torch.tensor([[True, False, True], [True, True, True], [False, False, False]])
    fixed, count = empty_graph_fallback(hard, logits, valid)
    assert fixed.tolist() == [[0., 0., 1.], [1., 0., 0.], [0., 0., 0.]]
    assert int(count) == 1


def test_empty_graph_fallback_ties_use_first_valid_edge():
    hard = torch.zeros((1, 3))
    fixed, count = empty_graph_fallback(hard, torch.tensor([[2., 2., 0.]]), torch.ones((1, 3), dtype=torch.bool))
    assert fixed.tolist() == [[1., 0., 0.]]
    assert int(count) == 1


# --- Node membership / target reachability ----------------------------------


def test_endpoint_membership_hard_and_soft_are_hand_computable(small_topology):
    b = torch.tensor([[1., 0.], [0., 0.]])
    y = torch.tensor([[0.2, 0.5], [0.3, 0.0]])
    hard, soft = endpoint_membership(b, y, small_topology, n_max=4)
    torch.testing.assert_close(hard, torch.tensor([[1., 1., 0., 0.], [0., 0., 0., 0.]]))
    # q_v = 1 - product_{incident e} (1-y_e)
    torch.testing.assert_close(
        soft, torch.tensor([[0.2, 0.6, 0.5, 0.], [0.3, 0.3, 0., 0.]]), atol=1e-6, rtol=0
    )


def test_endpoint_membership_soft_path_is_differentiable(small_topology):
    b = torch.zeros(2, 2)
    y = torch.tensor([[0.2, 0.5], [0.3, 0.0]], requires_grad=True)
    _, soft = endpoint_membership(b, y, small_topology, n_max=4)
    soft.sum().backward()
    assert y.grad is not None
    assert torch.isfinite(y.grad).all()
    assert y.grad[0, 0] > 0 and y.grad[0, 1] > 0 and y.grad[1, 0] > 0
    assert y.grad[1, 1] == 0  # padded edge does not participate


def test_target_reachability_uses_only_selected_edges(small_topology):
    # Graph a keeps 0--1, not 1--2; graph b keeps no edges.
    hard = torch.tensor([[1., 0.], [0., 0.]])
    root = torch.tensor([0, 0])
    reached = target_reachability(hard, small_topology, root, n_max=4)
    assert reached.tolist() == [[True, True, False, False], [True, False, False, False]]


def test_target_anchor_diagnostics_count_unreachable_retained_edges(small_topology):
    # Graph a keeps only 1--2, away from target 0; graph b keeps 0--1.
    hard = torch.tensor([[0., 1.], [1., 0.]])
    result = target_anchor_diagnostics(hard, small_topology, torch.tensor([0, 1]), n_max=4)
    assert result["target_isolated_by_example"] == [True, False]
    assert result["target_isolated_rate"] == pytest.approx(0.5)
    assert result["unreachable_edge_fraction"] == pytest.approx(0.5)


def test_target_anchor_diagnostics_no_selected_edges(small_topology):
    result = target_anchor_diagnostics(torch.zeros(2, 2), small_topology, torch.tensor([0, 1]), n_max=4)
    assert result["target_isolated_rate"] == 1.0
    assert result["unreachable_edge_fraction"] == 0.0


def test_role_node_mass_full_and_masked_and_anchor_override():
    validity = torch.tensor([[True, True, True, False], [True, True, False, False]])
    membership = torch.tensor([[0., 0.3, 1., 0.9], [0., 0., 0.9, 0.]])
    full = role_node_mass(validity)
    masked = role_node_mass(validity, membership=membership)
    anchored = role_node_mass(validity, membership=membership, anchors_local=torch.tensor([0, 1]))
    torch.testing.assert_close(full, validity.float())
    torch.testing.assert_close(masked, torch.tensor([[0., 0.3, 1., 0.], [0., 0., 0., 0.]]))
    torch.testing.assert_close(anchored, torch.tensor([[1., 0.3, 1., 0.], [0., 1., 0., 0.]]))


def test_role_node_mass_passes_gradients_to_membership():
    membership = torch.tensor([[0.2, 0.7]], requires_grad=True)
    mass = role_node_mass(torch.tensor([[True, False]]), membership=membership)
    mass.sum().backward()
    torch.testing.assert_close(membership.grad, torch.tensor([[1., 0.]]))


# --- Structural cost ---------------------------------------------------------


def test_rationale_geodesic_cost_matches_shortest_paths(small_topology):
    b = torch.tensor([[1., 1.], [1., 0.]])
    cost = rationale_geodesic_cost(b, small_topology, n_max=4, max_hops=2)
    expected_a = torch.tensor([
        [0., 0.5, 1., 1.],
        [0.5, 0., 0.5, 1.],
        [1., 0.5, 0., 1.],
        [1., 1., 1., 0.],
    ])
    torch.testing.assert_close(cost[0], expected_a)
    assert cost[1, 0, 1] == 0.5
    assert cost[1, 0, 2] == 1.0
    assert cost.shape == (2, 4, 4)


def test_rationale_geodesic_cost_kept_edges_only_and_detached(small_topology):
    b = torch.tensor([[1., 0.], [0., 0.]], requires_grad=True)
    cost = rationale_geodesic_cost(b, small_topology, n_max=4, max_hops=3)
    assert cost[0, 0, 1] == pytest.approx(1 / 3)
    assert cost[0, 0, 2] == 1.0
    assert cost[1, 0, 1] == 1.0
    assert cost.requires_grad is False
    assert torch.isfinite(cost).all()


def test_rationale_geodesic_cost_rejects_nonpositive_cap(small_topology):
    with pytest.raises(ValueError, match="max_hops"):
        rationale_geodesic_cost(torch.ones(2, 2), small_topology, n_max=4, max_hops=0)


# --- Literal edge-subgraph extraction ----------------------------------------


def test_build_rationale_batch_keeps_edges_and_relabels_nodes(small_batch):
    # a: retain 1--2, b: retain 0--1. Both directed arcs are selected.
    keep = torch.tensor([False, False, True, True, True, True])
    output = build_rationale_batch(small_batch, keep)
    a, b = output.to_data_list()
    assert a.num_nodes == 2 and b.num_nodes == 2
    torch.testing.assert_close(a.x, small_batch.x[[1, 2]])
    torch.testing.assert_close(b.x, small_batch.x[[4, 5]])
    expected_edges = torch.tensor([[0, 1], [1, 0]])
    torch.testing.assert_close(a.edge_index, expected_edges)
    torch.testing.assert_close(b.edge_index, expected_edges)
    torch.testing.assert_close(a.edge_attr, torch.tensor([[2.], [3.]]))
    torch.testing.assert_close(b.edge_attr, torch.tensor([[10.], [11.]]))
    assert a.y.item() == 0 and b.y.item() == 1


def test_build_rationale_batch_preserves_metadata(small_batch):
    output = build_rationale_batch(small_batch, torch.ones(6, dtype=torch.bool))
    a, b = output.to_data_list()
    assert a.graph_id == "a" and b.graph_id == "b"
    assert a.candidate_ordinal.item() == 17
    assert b.candidate_ordinal.item() == 18


def test_build_rationale_batch_anchor_survives_with_zero_edges(small_batch):
    # The flat node positions of graph a's node 3 and graph b's node 1.
    output = build_rationale_batch(
        small_batch, torch.zeros(6, dtype=torch.bool), anchors=torch.tensor([3, 5])
    )
    a, b = output.to_data_list()
    assert a.num_nodes == b.num_nodes == 1
    assert a.edge_index.shape == (2, 0) and b.edge_index.shape == (2, 0)
    torch.testing.assert_close(a.x, small_batch.x[[3]])
    torch.testing.assert_close(b.x, small_batch.x[[5]])
    assert a.target_node_index.item() == 0
    assert b.target_node_index.item() == 0


def test_build_rationale_batch_without_edges_or_anchor_raises(small_batch):
    with pytest.raises(ValueError, match="retained no nodes"):
        build_rationale_batch(small_batch, torch.zeros(6, dtype=torch.bool))


def test_build_rationale_batch_rejects_nonboolean_selection(small_batch):
    with pytest.raises(ValueError, match="boolean"):
        build_rationale_batch(small_batch, torch.ones(6))


def test_build_rationale_batch_rejects_wrong_anchor_count(small_batch):
    with pytest.raises(ValueError, match="exactly one"):
        build_rationale_batch(small_batch, torch.ones(6, dtype=torch.bool), anchors=torch.tensor([0]))


# --- Edge scorer and gate expansion -----------------------------------------


def test_edge_representations_are_symmetric_and_padded(small_topology):
    h = torch.tensor([
        [[1., 2.], [3., 5.], [6., 9.], [10., 11.]],
        [[10., 0.], [0., 10.], [0., 0.], [0., 0.]],
    ])
    r, valid = edge_representations(h, small_topology)
    assert r.shape == (2, 2, 4)
    assert valid.tolist() == [[True, True], [True, False]]
    torch.testing.assert_close(r[0, 0], torch.tensor([4., 7., 2., 3.]))
    torch.testing.assert_close(r[0, 1], torch.tensor([9., 14., 3., 4.]))
    torch.testing.assert_close(r[1, 0], torch.tensor([10., 10., 10., 10.]))
    torch.testing.assert_close(r[1, 1], torch.zeros(4))


def test_arc_gates_use_same_undirected_decision_for_reverse_arcs(small_topology):
    gates = torch.tensor([[0.1, 0.9], [0.7, 0.0]])
    arcs = arc_gates_from_undirected(gates, small_topology)
    torch.testing.assert_close(arcs, torch.tensor([0.1, 0.1, 0.9, 0.9, 0.7, 0.7]))


def test_arc_gate_gradients_accumulate_over_both_directions(small_topology):
    gates = torch.tensor([[0.1, 0.9], [0.7, 0.0]], requires_grad=True)
    arc_gates_from_undirected(gates, small_topology).sum().backward()
    torch.testing.assert_close(gates.grad, torch.tensor([[2., 2.], [2., 0.]]))


def test_edge_masker_initial_logit_matches_retention_prior():
    torch.manual_seed(3)
    masker = EdgeMasker(node_dim=2, hidden_dim=8, init_retention=0.8)
    r = torch.randn(4, 3, 4)
    logits = masker(r)
    assert logits.shape == (4, 3)
    torch.testing.assert_close(
        logits, torch.full((4, 3), math.log(0.8 / 0.2)), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(logits.sigmoid(), torch.full((4, 3), 0.8), atol=1e-6, rtol=0)
    torch.testing.assert_close(masker.net[-1].weight, torch.zeros_like(masker.net[-1].weight))


def test_edge_masker_rejects_wrong_representation_width():
    masker = EdgeMasker(node_dim=2)
    with pytest.raises(ValueError, match="width 4"):
        masker(torch.ones(3, 5))


def test_edge_masker_backpropagates_to_trainable_parameters():
    torch.manual_seed(4)
    masker = EdgeMasker(node_dim=2, hidden_dim=8, init_retention=0.8)
    input_features = torch.randn(12, 4)
    logits = masker(input_features)
    logits.sum().backward()
    assert masker.net[-1].bias.grad is not None
    torch.testing.assert_close(masker.net[-1].bias.grad, torch.tensor([12.]))
    assert masker.net[-1].weight.grad is not None
    assert torch.isfinite(masker.net[-1].weight.grad).all()


def test_pool_selected_nodes_is_weighted_sum_and_differentiable():
    embeddings = torch.tensor([
        [[1., 0.], [0., 3.], [4., 5.]],
        [[10., 0.], [0., 20.], [100., 100.]],
    ])
    validity = torch.tensor([[True, True, True], [True, True, False]])
    weights = torch.tensor([1., 0., 1., 0., 1.], requires_grad=True)
    batch = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
    pooled = pool_selected_nodes(embeddings, validity, weights, batch)
    torch.testing.assert_close(pooled, torch.tensor([[5., 5.], [0., 20.]]))
    pooled.sum().backward()
    torch.testing.assert_close(weights.grad, torch.tensor([1., 3., 9., 10., 20.]))
