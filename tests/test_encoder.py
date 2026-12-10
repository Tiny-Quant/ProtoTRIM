import pytest
import torch
from torch import nn
from torch_geometric.data import Batch, Data

from prototrim2.model.encoder import (
    CanonicalGINEEncoder,
    CanonicalGINEncoder,
    CanonicalUpdateBlock,
    ContextEncoder,
    NodeEncoding,
    RationaleBatchNorm1d,
    build_encoder,
    target_node_positions,
)

DTYPE = torch.float64


def graph_batch(xs, edges=None, edge_attrs=None):
    """Construct a deterministic PyG batch; edge tuples are (source, target)."""
    if edges is None:
        edges = [[] for _ in xs]
    data = []
    for i, (node_features, edge_pairs) in enumerate(zip(xs, edges, strict=True)):
        x = torch.tensor(node_features, dtype=DTYPE)
        edge_index = (
            torch.tensor(edge_pairs, dtype=torch.long).T.contiguous()
            if edge_pairs else torch.empty((2, 0), dtype=torch.long)
        )
        kwargs = {"x": x, "edge_index": edge_index}
        if edge_attrs is not None:
            kwargs["edge_attr"] = torch.tensor(edge_attrs[i], dtype=DTYPE).reshape(
                -1, len(edge_attrs[i][0]) if edge_attrs[i] else 1
            )
        data.append(Data(**kwargs))
    return Batch.from_data_list(data)


class IdentityUpdate(nn.Module):
    """Replace the MLP only in hand-calculated message-passing tests."""

    def forward(self, values, participation=None):
        return values


# -- Node encoding and target indices --


def test_target_positions_valid_flat_indices():
    batch = graph_batch([[[1.0], [2.0]], [[3.0], [4.0], [5.0]]])
    batch.target_node_index = torch.tensor([1, 4])  # graph 0 node 1; graph 1 node 2
    torch.testing.assert_close(target_node_positions(batch), torch.tensor([1, 4]))


def test_target_positions_requires_one_target_per_graph():
    batch = graph_batch([[[1.0], [2.0]], [[3.0]]])
    with pytest.raises(ValueError, match="target_node_index"):
        target_node_positions(batch)
    batch.target_node_index = torch.tensor([0])
    with pytest.raises(ValueError, match="one target"):
        target_node_positions(batch)


@pytest.mark.parametrize("roots,error", [
    ([-1, 2], "out of range"),
    ([0, 3], "out of range"),
    ([2, 0], "does not belong"),
])
def test_target_positions_rejects_invalid_or_foreign_nodes(roots, error):
    batch = graph_batch([[[1.0], [2.0]], [[3.0]]])
    batch.target_node_index = torch.tensor(roots)
    with pytest.raises(ValueError, match=error):
        target_node_positions(batch)


def test_no_message_layers_preserve_node_embeddings_and_padding():
    batch = graph_batch([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0]]])
    encoder = CanonicalGINEncoder(input_dim=2, hidden_dim=4, num_layers=1)
    result = encoder(batch)
    assert isinstance(result, NodeEncoding)
    assert encoder.node_embedding_dim == 2  # input_dim, not hidden_dim
    assert encoder.node_dims == (2,)
    assert result.node_embeddings.shape == (2, 2, 2)
    torch.testing.assert_close(result.node_embeddings[0], batch.x[:2])
    torch.testing.assert_close(result.node_embeddings[1, 0], batch.x[2])
    torch.testing.assert_close(result.node_validity, torch.tensor([[True, True], [True, False]]))
    torch.testing.assert_close(result.node_embeddings[1, 1], torch.zeros(2, dtype=DTYPE))


# -- Canonical encoder architecture and update block --


@pytest.mark.parametrize("kwargs,error", [
    ({"num_layers": 0}, "num_layers"),
    ({"num_mlp_layers": 1}, "num_mlp_layers"),
    ({"trainable_eps": True}, "trainable_eps"),
])
def test_encoder_rejects_noncanonical_settings(kwargs, error):
    params = dict(input_dim=2, hidden_dim=3, num_layers=2)
    params.update(kwargs)
    with pytest.raises(ValueError, match=error):
        CanonicalGINEncoder(**params)


def test_block_depth_and_output_nonnegative():
    encoder = CanonicalGINEncoder(input_dim=3, hidden_dim=5, num_layers=4)
    assert len(encoder.blocks) == 3  # num_layers - 1 updates
    assert encoder.layer_read_dims == (3, 5, 5, 5)
    assert encoder.node_embedding_dim == 5
    block = encoder.blocks[0]
    assert isinstance(block, CanonicalUpdateBlock)
    assert block.linear1.in_features == 3
    assert block.linear2.out_features == 5
    encoder.eval()
    out = block(torch.randn(4, 3))
    assert out.shape == (4, 5)
    assert bool((out >= 0).all())  # final ReLU


@pytest.mark.parametrize("rationale_norm,expected_norm", [
    (False, nn.BatchNorm1d),
    (True, RationaleBatchNorm1d),
])
def test_block_normalization_selection(rationale_norm, expected_norm):
    block = CanonicalUpdateBlock(2, 3, rationale_norm=rationale_norm)
    assert isinstance(block.norm1, expected_norm)
    assert isinstance(block.norm2, expected_norm)
    if not rationale_norm:
        assert type(block.norm1) is nn.BatchNorm1d


# -- Manual GIN and GINE equations --


def test_gin_adds_incoming_neighbors_and_self_features():
    # Directed arcs 0 -> 1 and 1 -> 2, so (I + A^T) x = [1, 3, 5].
    batch = graph_batch([[[1.0], [2.0], [3.0]]], edges=[[(0, 1), (1, 2)]])
    model = CanonicalGINEncoder(input_dim=1, hidden_dim=1, num_layers=2)
    model.blocks[0] = IdentityUpdate()
    actual = model(batch).node_embeddings[0, :, 0]
    torch.testing.assert_close(actual, torch.tensor([1.0, 3.0, 5.0], dtype=DTYPE))


def test_gin_edge_gate_scales_messages_not_self_features():
    batch = graph_batch([[[1.0], [2.0], [3.0]]], edges=[[(0, 1), (1, 2)]])
    model = CanonicalGINEncoder(input_dim=1, hidden_dim=1, num_layers=2)
    model.blocks[0] = IdentityUpdate()
    actual = model(batch, edge_gate=torch.tensor([0.0, 0.5])).node_embeddings[0, :, 0]
    torch.testing.assert_close(actual, torch.tensor([1.0, 2.0, 4.0], dtype=DTYPE))


def test_gin_gradient_flows_to_edges_and_nodes():
    batch = graph_batch([[[1.0], [2.0]]], edges=[[(0, 1)]])
    batch.x.requires_grad_()
    gate = torch.tensor([0.4], dtype=DTYPE, requires_grad=True)
    model = CanonicalGINEncoder(input_dim=1, hidden_dim=1, num_layers=2)
    model.blocks[0] = IdentityUpdate()
    model(batch, edge_gate=gate).node_embeddings.sum().backward()
    torch.testing.assert_close(gate.grad, torch.tensor([1.0], dtype=DTYPE))
    torch.testing.assert_close(batch.x.grad[:, 0], torch.tensor([1.4, 1.0], dtype=DTYPE))


def test_gine_edge_conditioning_relu_and_gating():
    batch = graph_batch(
        [[[1.0], [2.0], [3.0]]], edges=[[(0, 1), (1, 2)]],
        edge_attrs=[[[4.0], [-3.0]]],
    )
    model = CanonicalGINEEncoder(input_dim=1, hidden_dim=1, num_layers=2, edge_dim=1).double()
    model.blocks[0] = IdentityUpdate()
    with torch.no_grad():
        model.edge_projectors[0].weight.fill_(1.0)
        model.edge_projectors[0].bias.zero_()
    actual = model(batch).node_embeddings[0, :, 0]
    # messages = ReLU(1+4)=5 and ReLU(2-3)=0
    torch.testing.assert_close(actual, torch.tensor([1.0, 7.0, 3.0], dtype=DTYPE))
    gated = model(batch, edge_gate=torch.tensor([0.5, 1.0])).node_embeddings[0, :, 0]
    torch.testing.assert_close(gated, torch.tensor([1.0, 4.5, 3.0], dtype=DTYPE))


def test_gine_gradient_reaches_edge_features_and_projection():
    batch = graph_batch([[[1.0], [2.0]]], edges=[[(0, 1)]], edge_attrs=[[[1.0]]])
    batch.edge_attr.requires_grad_()
    model = CanonicalGINEEncoder(input_dim=1, hidden_dim=1, num_layers=2, edge_dim=1).double()
    model.blocks[0] = IdentityUpdate()
    with torch.no_grad():
        model.edge_projectors[0].weight.fill_(1.0)
        model.edge_projectors[0].bias.zero_()
    model(batch).node_embeddings.sum().backward()
    torch.testing.assert_close(batch.edge_attr.grad, torch.ones_like(batch.edge_attr))
    assert model.edge_projectors[0].weight.grad is not None
    assert model.edge_projectors[0].weight.grad.item() > 0


@pytest.mark.parametrize("encoder_type", ["gin", "gine"])
def test_edge_gate_and_node_participation_validate_lengths(encoder_type):
    batch = graph_batch([[[1.0], [2.0]]], edges=[[(0, 1)]], edge_attrs=[[[1.0]]])
    if encoder_type == "gin":
        model = CanonicalGINEncoder(input_dim=1, num_layers=1)
    else:
        model = CanonicalGINEEncoder(input_dim=1, num_layers=1, edge_dim=1)
    with pytest.raises(ValueError, match="edge_gate"):
        model(batch, edge_gate=torch.ones(2))
    with pytest.raises(ValueError, match="node_participation"):
        model(batch, node_participation=torch.ones(3))


def test_gine_requires_edge_attributes():
    batch = graph_batch([[[1.0], [2.0]]], edges=[[(0, 1)]])
    batch.edge_attr = None
    model = CanonicalGINEEncoder(input_dim=1, num_layers=1, edge_dim=1)
    with pytest.raises(ValueError, match="edge attributes"):
        model(batch)


@pytest.mark.parametrize("edge_dim", [None, 0, -1])
def test_gine_requires_positive_edge_dim(edge_dim):
    with pytest.raises(ValueError, match="edge_dim"):
        CanonicalGINEEncoder(input_dim=2, edge_dim=edge_dim)


# -- Rationale-specific BatchNorm --


def test_rationale_bn_matches_hand_calculated_weighted_statistics():
    bn = RationaleBatchNorm1d(2, affine=False).double()
    bn.train()
    x = torch.tensor([[1.0, 2.0], [3.0, 6.0], [100.0, -100.0]], dtype=DTYPE)
    part = torch.tensor([1.0, 1.0, 0.0], dtype=DTYPE)
    out = bn(x, part)
    mean = torch.tensor([2.0, 4.0], dtype=DTYPE)
    var = torch.tensor([1.0, 4.0], dtype=DTYPE)  # biased training variance
    expected = (x - mean) / torch.sqrt(var + bn.eps)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(bn.running_mean, mean * 0.1)
    torch.testing.assert_close(bn.running_var, torch.tensor([1.1, 1.7], dtype=DTYPE))
    assert bn.num_batches_tracked.item() == 1


def test_rationale_bn_without_participation_matches_normal_bn():
    x = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, -2.0]], dtype=DTYPE)
    bn = RationaleBatchNorm1d(2).double()
    baseline = nn.BatchNorm1d(2).double()
    baseline.load_state_dict(bn.state_dict())
    torch.testing.assert_close(bn(x), baseline(x))


def test_rationale_bn_eval_ignores_participation():
    bn = RationaleBatchNorm1d(2).double().eval()
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=DTYPE)
    a = bn(x, torch.tensor([1.0, 0.0]))
    b = bn(x)
    torch.testing.assert_close(a, b)


def test_rationale_bn_uses_float64_to_avoid_float32_square_overflow():
    bn = RationaleBatchNorm1d(1, affine=False, track_running_stats=False).train()
    x = torch.tensor([[1e30], [-1e30], [5e29]], dtype=torch.float32)
    output = bn(x, torch.tensor([1.0, 1.0, 0.0]))
    assert torch.isfinite(output).all()
    # Running statistics are deliberately disabled: float32 buffers cannot
    # represent a variance on the order of 1e60 even though the forward can.


def test_rationale_bn_participation_gradients_exist():
    bn = RationaleBatchNorm1d(1, affine=False).double().train()
    x = torch.tensor([[1.0], [3.0], [5.0]], dtype=DTYPE, requires_grad=True)
    part = torch.tensor([1.0, 0.0, 1.0], dtype=DTYPE, requires_grad=True)
    bn(x, part).square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert part.grad is not None and torch.isfinite(part.grad).all()


@pytest.mark.parametrize("part", [torch.ones(1), torch.ones(3)])
def test_rationale_bn_rejects_wrong_participation_length(part):
    bn = RationaleBatchNorm1d(1).train()
    with pytest.raises(ValueError, match="align"):
        bn(torch.ones(2, 1), part)


def test_rationale_bn_rejects_nonfinite_participating_square():
    bn = RationaleBatchNorm1d(1, affine=False).double().train()
    x = torch.tensor([[1e200], [-1e200]], dtype=DTYPE)
    with pytest.raises(RuntimeError, match="non-finite squared deviation"):
        bn(x, torch.ones(2, dtype=DTYPE))


def test_rationale_bn_ignores_huge_nonparticipating_row_in_stats():
    bn = RationaleBatchNorm1d(1, affine=False).double().train()
    x = torch.tensor([[1.0], [3.0], [1e200]], dtype=DTYPE)
    out = bn(x, torch.tensor([1.0, 1.0, 0.0], dtype=DTYPE))
    assert torch.isfinite(out[:2]).all()
    torch.testing.assert_close(bn.running_mean, torch.tensor([0.2], dtype=DTYPE))


# -- Context-only structural features and encoder factory --


def test_context_without_structure_passes_through():
    base = CanonicalGINEncoder(input_dim=2, num_layers=1)
    wrapper = ContextEncoder(base, input_dim=2, structural_features=False)
    batch = graph_batch([[[1.0, 2.0], [3.0, 4.0]]])
    result = wrapper(batch)
    torch.testing.assert_close(result.node_embeddings[0], batch.x)
    assert wrapper.blocks is base.blocks
    assert wrapper.node_embedding_dim == 2


def test_context_without_structure_rejects_supplied_features():
    batch = graph_batch([[[1.0, 2.0]]])
    batch.structural_features = torch.zeros(1, 3, dtype=DTYPE)
    wrapper = ContextEncoder(CanonicalGINEncoder(input_dim=2, num_layers=1), 2, False)
    with pytest.raises(ValueError, match="disabled"):
        wrapper(batch)


def test_context_with_structure_projects_without_mutating_input():
    batch = graph_batch([[[1.0, 2.0], [3.0, 4.0]]])
    batch.structural_features = torch.tensor([[5., 6., 7.], [8., 9., 10.]], dtype=DTYPE)
    wrapper = ContextEncoder(
        CanonicalGINEncoder(input_dim=2, num_layers=1),
        input_dim=2, structural_features=True,
    ).double()
    with torch.no_grad():
        wrapper.structural_projection.weight.copy_(
            torch.tensor([[1., 0., 0.], [0., 1., 0.]], dtype=DTYPE)
        )
    original = batch.x.clone()
    result = wrapper(batch)
    torch.testing.assert_close(result.node_embeddings[0],
                               torch.tensor([[6., 8.], [11., 13.]], dtype=DTYPE))
    torch.testing.assert_close(batch.x, original)


@pytest.mark.parametrize("missing", [True, False])
def test_context_with_structure_requires_three_columns(missing):
    batch = graph_batch([[[1.0, 2.0]]])
    if not missing:
        batch.structural_features = torch.ones(1, 2, dtype=DTYPE)
    wrapper = ContextEncoder(CanonicalGINEncoder(input_dim=2, num_layers=1), 2, True)
    with pytest.raises(ValueError, match=r"\[N,3\]"):
        wrapper(batch)


def test_encoder_factory_returns_correct_types():
    common = dict(input_dim=2, hidden_dim=3, num_layers=2,
                  num_mlp_layers=2, trainable_eps=False)
    assert isinstance(build_encoder(encoder_type="gin", edge_dim=None, **common),
                      CanonicalGINEncoder)
    assert isinstance(build_encoder(encoder_type="gine", edge_dim=4, **common),
                      CanonicalGINEEncoder)


@pytest.mark.parametrize("encoder_type,edge_dim,error", [
    ("gin", 2, "edge_dim"),
    ("gine", None, "edge_dim"),
    ("unknown", None, "unknown encoder_type"),
])
def test_encoder_factory_rejects_invalid_options(encoder_type, edge_dim, error):
    with pytest.raises(ValueError, match=error):
        build_encoder(input_dim=2, hidden_dim=3, num_layers=2,
                      num_mlp_layers=2, trainable_eps=False,
                      encoder_type=encoder_type, edge_dim=edge_dim)
