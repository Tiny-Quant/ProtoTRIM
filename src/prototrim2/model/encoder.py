"""Node-only GIN/GINE encoders for six_step_v1."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch


@dataclass(frozen=True)
class NodeEncoding:
    """Dense node embeddings and validity only; readout belongs to geometry."""

    node_embeddings: Tensor
    node_validity: Tensor


def target_node_positions(batch: Batch) -> Tensor:
    """Return flat target positions, validating exactly one root per example."""
    index = getattr(batch, "target_node_index", None)
    if index is None:
        raise ValueError("node-task examples require target_node_index")
    index = index.reshape(-1).long()
    graphs = int(batch.num_graphs)
    if int(index.numel()) != graphs:
        raise ValueError(f"expected one target per example, got {int(index.numel())} for {graphs}")
    if bool(((index < 0) | (index >= int(batch.x.size(0)))).any()):
        raise ValueError("target_node_index is out of range")
    if not bool(torch.equal(batch.batch[index], torch.arange(graphs, device=index.device))):
        raise ValueError("target_node_index does not belong to its own example")
    return index


class RationaleBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm whose training statistics exclude virtual non-rationale nodes.

    ``participation`` is hard in its forward value and may carry a
    straight-through gradient. Literal rationale batches contain participants
    only, so their training statistics match the virtual path on retained nodes.
    """

    def forward(self, input: Tensor, participation: Tensor | None = None) -> Tensor:
        """Participation-weighted batch normalization, computed in float64.

        With ``w_i`` the participation of row ``i``, ``N = max(sum_i w_i, 1)``:

            mu_c      = sum_i w_i x_ic / N
            d_ic      = x_ic - mu_c
            var_c     = sum_i w_i d_ic^2 / N           (biased, as in BatchNorm)
            y_ic      = gamma_c d_ic / sqrt(var_c + eps) + beta_c

        Accumulation is in float64 so that finite float32 activations whose squares
        exceed the float32 range (about 1.8e19) do not overflow. Rows with ``w_i = 0``
        contribute nothing to the statistics: their squared deviation is replaced by
        zero only when it is non-finite, which keeps the straight-through gradient
        ``d var / d w_i = d_ic^2 / N`` exactly where it is finite and avoids the
        ``inf * 0 = NaN`` artefact. A non-finite squared deviation on a participating
        row is an error, never a silent value.
        """
        if not self.training or participation is None:
            return super().forward(input)
        if input.ndim != 2:
            raise ValueError("rationale BatchNorm expects [nodes, channels]")
        weight = participation.reshape(-1, 1).to(dtype=torch.float64, device=input.device)
        if weight.size(0) != input.size(0):
            raise ValueError("node participation must align with BatchNorm rows")
        x = input.to(torch.float64)
        count = weight.sum().clamp_min(1.0)
        mean = (x * weight).sum(dim=0) / count
        centered = x - mean
        square = centered * centered
        participating = (weight > 0).expand_as(square)
        if not bool(torch.isfinite(square[participating]).all()):
            raise RuntimeError(
                "rationale BatchNorm: non-finite squared deviation on a participating row "
                "(activations exceed float64 range)"
            )
        square = torch.where(torch.isfinite(square), square, torch.zeros_like(square))
        variance = (square * weight).sum(dim=0) / count
        if self.track_running_stats:
            with torch.no_grad():
                self.num_batches_tracked.add_(1)
                factor = (
                    1.0 / float(self.num_batches_tracked)
                    if self.momentum is None
                    else float(self.momentum)
                )
                unbiased = (
                    variance.detach() * count.detach() / (count.detach() - 1.0).clamp_min(1.0)
                )
                self.running_mean.lerp_(
                    mean.detach().to(self.running_mean.dtype), factor
                )
                self.running_var.lerp_(unbiased.to(self.running_var.dtype), factor)
        output = centered * torch.rsqrt(variance + self.eps)
        if self.affine:
            output = output * self.weight.to(torch.float64) + self.bias.to(torch.float64)
        return output.to(input.dtype)


class CanonicalUpdateBlock(nn.Module):
    """Linear -> rationale-aware BatchNorm -> ReLU, twice."""

    def __init__(self, in_dim: int, hidden_dim: int, *, rationale_norm: bool) -> None:
        super().__init__()
        norm = RationaleBatchNorm1d if rationale_norm else nn.BatchNorm1d
        self.linear1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = norm(hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = norm(hidden_dim)

    def forward(self, values: Tensor, participation: Tensor | None = None) -> Tensor:
        values = self.linear1(values)
        if isinstance(self.norm1, RationaleBatchNorm1d):
            values = self.norm1(values, participation)
        else:
            values = self.norm1(values)
        values = F.relu(values)
        values = self.linear2(values)
        if isinstance(self.norm2, RationaleBatchNorm1d):
            values = self.norm2(values, participation)
        else:
            values = self.norm2(values)
        return F.relu(values)


class _NodeEncoder(nn.Module):
    """Shared node message-passing implementation; no graph readout exists."""

    def _init_common(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_mlp_layers: int,
        trainable_eps: bool,
        rationale_norm: bool,
    ) -> None:
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if num_mlp_layers != 2:
            raise ValueError("canonical encoder requires num_mlp_layers == 2")
        if trainable_eps:
            raise ValueError("canonical encoder uses trainable_eps=False")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.node_embedding_dim = self.hidden_dim if self.num_layers > 1 else self.input_dim
        self.node_dims = tuple([self.input_dim] + [self.hidden_dim] * (self.num_layers - 1))
        self.blocks = nn.ModuleList(
            [
                CanonicalUpdateBlock(
                    self.node_dims[index],
                    self.hidden_dim,
                    rationale_norm=rationale_norm,
                )
                for index in range(self.num_layers - 1)
            ]
        )

    @property
    def layers(self) -> nn.ModuleList:
        return self.blocks

    @property
    def layer_read_dims(self) -> tuple[int, ...]:
        return self.node_dims

    def _finish(self, hidden: Tensor, batch: Batch) -> NodeEncoding:
        dense, validity = to_dense_batch(hidden, batch.batch)
        return NodeEncoding(node_embeddings=dense, node_validity=validity)


class CanonicalGINEncoder(_NodeEncoder):
    """GIN node encoder; edge gates multiply neighbor messages only."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 5,
        num_mlp_layers: int = 2,
        trainable_eps: bool = False,
        rationale_norm: bool = False,
    ) -> None:
        super().__init__()
        self._init_common(
            input_dim,
            hidden_dim,
            num_layers,
            num_mlp_layers,
            trainable_eps,
            rationale_norm,
        )

    def forward(
        self,
        batch: Batch,
        *,
        edge_gate: Tensor | None = None,
        node_participation: Tensor | None = None,
    ) -> NodeEncoding:
        if edge_gate is not None and edge_gate.numel() != batch.edge_index.size(1):
            raise ValueError("edge_gate must align with batch.edge_index")
        if node_participation is not None and node_participation.numel() != batch.x.size(0):
            raise ValueError("node_participation must align with batch.x")
        hidden = batch.x
        src, dst = batch.edge_index
        for block in self.blocks:
            messages = hidden[src]
            if edge_gate is not None:
                messages = messages * edge_gate.unsqueeze(-1)
            neighbor_sum = hidden.new_zeros(hidden.shape)
            neighbor_sum.index_add_(0, dst, messages)
            hidden = block(neighbor_sum + hidden, node_participation)
        return self._finish(hidden, batch)


class CanonicalGINEEncoder(_NodeEncoder):
    """GINE node encoder with edge-conditioned neighbor messages."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 5,
        num_mlp_layers: int = 2,
        trainable_eps: bool = False,
        edge_dim: int | None = None,
        rationale_norm: bool = False,
    ) -> None:
        super().__init__()
        if edge_dim is None or edge_dim < 1:
            raise ValueError(f"edge_dim must be >= 1 for GINE, got {edge_dim}")
        self._init_common(
            input_dim,
            hidden_dim,
            num_layers,
            num_mlp_layers,
            trainable_eps,
            rationale_norm,
        )
        self.edge_dim = int(edge_dim)
        self.edge_projectors = nn.ModuleList(
            [
                nn.Linear(self.edge_dim, self.node_dims[index])
                for index in range(self.num_layers - 1)
            ]
        )

    def forward(
        self,
        batch: Batch,
        *,
        edge_gate: Tensor | None = None,
        node_participation: Tensor | None = None,
    ) -> NodeEncoding:
        if batch.edge_attr is None:
            raise ValueError("GINE encoder requires edge attributes")
        if edge_gate is not None and edge_gate.numel() != batch.edge_index.size(1):
            raise ValueError("edge_gate must align with batch.edge_index")
        if node_participation is not None and node_participation.numel() != batch.x.size(0):
            raise ValueError("node_participation must align with batch.x")
        hidden = batch.x
        src, dst = batch.edge_index
        for block, projector in zip(self.blocks, self.edge_projectors, strict=True):
            messages = F.relu(hidden[src] + projector(batch.edge_attr))
            if edge_gate is not None:
                messages = messages * edge_gate.unsqueeze(-1)
            neighbor_sum = hidden.new_zeros(hidden.shape)
            neighbor_sum.index_add_(0, dst, messages)
            hidden = block(neighbor_sum + hidden, node_participation)
        return self._finish(hidden, batch)


class ContextEncoder(nn.Module):
    """E_F wrapper with an optional context-only structural input stream."""

    def __init__(self, encoder: nn.Module, input_dim: int, structural_features: bool) -> None:
        super().__init__()
        self.encoder = encoder
        self.structural_projection = (
            nn.Linear(3, int(input_dim), bias=False) if structural_features else None
        )
        if self.structural_projection is not None:
            nn.init.xavier_uniform_(self.structural_projection.weight)

    @property
    def blocks(self) -> nn.ModuleList:
        return self.encoder.blocks

    @property
    def hidden_dim(self) -> int:
        return self.encoder.hidden_dim

    @property
    def node_embedding_dim(self) -> int:
        return self.encoder.node_embedding_dim

    def forward(self, batch: Batch) -> NodeEncoding:
        if self.structural_projection is None:
            if hasattr(batch, "structural_features"):
                raise ValueError(
                    "structural_features supplied while context augmentation is disabled"
                )
            return self.encoder(batch)
        structural = getattr(batch, "structural_features", None)
        if structural is None or structural.shape != (batch.x.size(0), 3):
            raise ValueError("E_F requires per-node structural_features with shape [N,3]")
        prepared = copy.copy(batch)
        prepared.x = batch.x + self.structural_projection(structural)
        return self.encoder(prepared)


def build_encoder(
    *,
    input_dim: int,
    edge_dim: int | None,
    encoder_type: str,
    hidden_dim: int,
    num_layers: int,
    num_mlp_layers: int,
    trainable_eps: bool,
    rationale_norm: bool = False,
) -> nn.Module:
    """Build a node-only canonical GIN/GINE encoder."""
    common = dict(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_mlp_layers=num_mlp_layers,
        trainable_eps=trainable_eps,
        rationale_norm=rationale_norm,
    )
    if encoder_type == "gin":
        if edge_dim is not None:
            raise ValueError("edge_dim must be None for gin encoder")
        return CanonicalGINEncoder(**common)
    if encoder_type == "gine":
        if edge_dim is None:
            raise ValueError("edge_dim is required for gine encoder")
        return CanonicalGINEEncoder(**common, edge_dim=edge_dim)
    raise ValueError(f"unknown encoder_type: {encoder_type!r}")
