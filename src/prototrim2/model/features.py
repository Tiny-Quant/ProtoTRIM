"""Shared conditional Hard-Concrete feature selection.

The selector scores raw input channels from caller-supplied target context. One
selector instance can be shared across instance and prototype roles; role data,
graph readouts, and structural features are intentionally absent from this API.
The returned gates are applied to raw features at the integration point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class FeatureSelectionOutput:
    """Feature gates and expected-L0 diagnostics, all indexed by ``[B, F]``."""

    logits: Tensor
    nonzero_probabilities: Tensor
    relaxed_gates: Tensor
    hard_st_gates: Tensor
    hard_deterministic_gates: Tensor
    expected_l0: Tensor
    retained_fraction: Tensor

    @property
    def parameters(self) -> Tensor:
        """Per-feature Hard-Concrete log-alpha parameters (same as ``logits``)."""
        return self.logits


class ConditionalFeatureSelector(nn.Module):
    """Predict shared feature gates from a target context ``[B, D]``.

    Training samples stretched Binary-Concrete gates and uses a hard
    straight-through value. Evaluation uses the posterior median, stretched
    and clipped to ``[0, 1]``, then tests whether the gate is nonzero. Unlike
    top-k feature masking, this deterministic rule can validly select no
    features.

    ``init_retention`` initializes the exact per-feature nonzero probability.
    The Hard-Concrete constants are buffers so they are included in
    ``state_dict`` alongside the learned conditional scorer.
    """

    def __init__(
        self,
        input_dim: int,
        num_features: int,
        init_retention: float = 0.9,
        beta: float = 2.0 / 3.0,
        gamma: float = -0.1,
        zeta: float = 1.1,
    ) -> None:
        super().__init__()
        if int(input_dim) <= 0:
            raise ValueError("input_dim must be positive")
        if int(num_features) <= 0:
            raise ValueError("num_features must be positive")
        if not 0.0 < float(init_retention) < 1.0:
            raise ValueError("init_retention must be strictly between zero and one")
        if float(beta) <= 0.0:
            raise ValueError("beta must be positive")
        if float(gamma) >= 0.0:
            raise ValueError("gamma must be negative")
        if float(zeta) <= 1.0:
            raise ValueError("zeta must be greater than one")

        self.input_dim = int(input_dim)
        self.num_features = int(num_features)
        self.scorer = nn.Linear(self.input_dim, self.num_features)
        self.register_buffer("beta", torch.tensor(float(beta)))
        self.register_buffer("gamma", torch.tensor(float(gamma)))
        self.register_buffer("zeta", torch.tensor(float(zeta)))
        self.register_buffer("init_retention", torch.tensor(float(init_retention)))

        # Calibrate log-alpha so the exact Hard-Concrete nonzero probability
        # starts at init_retention for every feature and every context.
        shift = float(beta) * math.log(-float(gamma) / float(zeta))
        initial_log_alpha = math.log(float(init_retention) / (1.0 - float(init_retention))) + shift
        nn.init.zeros_(self.scorer.weight)
        nn.init.constant_(self.scorer.bias, initial_log_alpha)

    def forward(
        self,
        target_context: Tensor,
        *,
        generator: torch.Generator | None = None,
        deterministic: bool | None = None,
    ) -> FeatureSelectionOutput:
        """Return stochastic training gates or deterministic evaluation gates."""
        if target_context.ndim != 2:
            raise ValueError("target_context must have shape [B, D]")
        if int(target_context.size(-1)) != self.input_dim:
            raise ValueError(
                f"target_context width must be {self.input_dim}, "
                f"got {int(target_context.size(-1))}"
            )

        logits = self.scorer(target_context)
        beta = self.beta.to(dtype=logits.dtype)
        gamma = self.gamma.to(dtype=logits.dtype)
        zeta = self.zeta.to(dtype=logits.dtype)
        nonzero_probabilities = torch.sigmoid(logits - beta * torch.log(-gamma / zeta))

        # The posterior median is used only for the stable deterministic
        # diagnostic/evaluation gate; it is not a probability-mass top-k rule.
        median = torch.sigmoid(logits / beta)
        deterministic_soft = (median * (zeta - gamma) + gamma).clamp(0.0, 1.0)
        hard_deterministic_gates = deterministic_soft > 0.0

        sample = self.training if deterministic is None else not bool(deterministic)
        if sample:
            eps = torch.finfo(logits.dtype).eps
            uniform = torch.rand(
                logits.shape,
                dtype=logits.dtype,
                device=logits.device,
                generator=generator,
            ).clamp(min=eps, max=1.0 - eps)
            logistic_noise = torch.log(uniform) - torch.log1p(-uniform)
            concrete = torch.sigmoid((logits + logistic_noise) / beta)
            relaxed_gates = (concrete * (zeta - gamma) + gamma).clamp(0.0, 1.0)
            hard = (relaxed_gates > 0.0).to(relaxed_gates.dtype)
            hard_st_gates = hard - relaxed_gates.detach() + relaxed_gates
        else:
            relaxed_gates = deterministic_soft
            hard_st_gates = hard_deterministic_gates.to(logits.dtype)

        expected_l0 = nonzero_probabilities.sum(dim=-1)
        retained_fraction = expected_l0 / float(self.num_features)
        return FeatureSelectionOutput(
            logits=logits,
            nonzero_probabilities=nonzero_probabilities,
            relaxed_gates=relaxed_gates,
            hard_st_gates=hard_st_gates,
            hard_deterministic_gates=hard_deterministic_gates,
            expected_l0=expected_l0,
            retained_fraction=retained_fraction,
        )

# ---------------------------------------------------------------------------
# Root and context structural features (formerly node_features.py)
# ---------------------------------------------------------------------------

import networkx as nx
from torch_geometric.data import Batch

from .encoder import target_node_positions

import torch
from torch import Tensor
from torch_geometric.data import Batch



def full_model_example_structural_features(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Return normalized degree, clustering, and core number for one example.

    For a node task, callers pass the original unmasked rooted ego/model
    example, never its larger source network.
    """
    if num_nodes < 0:
        raise ValueError("num_nodes must be non-negative")
    graph = nx.Graph()
    graph.add_nodes_from(range(int(num_nodes)))
    edges = {
        (min(int(u), int(v)), max(int(u), int(v)))
        for u, v in edge_index.detach().cpu().t().tolist()
        if int(u) != int(v)
    }
    graph.add_edges_from(sorted(edges))
    degree_scale = float(max(int(num_nodes) - 1, 1))
    degree = {node: graph.degree(node) / degree_scale for node in graph.nodes}
    clustering = nx.clustering(graph)
    core = nx.core_number(graph) if graph.number_of_edges() else dict.fromkeys(graph.nodes, 0)
    max_core = max(core.values(), default=0)
    return torch.tensor(
        [
            [degree[node], clustering[node], core[node] / max_core if max_core else 0.0]
            for node in range(int(num_nodes))
        ],
        dtype=torch.float32,
    ).reshape(int(num_nodes), 3)


def root_indicator(batch: Batch, task: str) -> Tensor | None:
    """Return flat binary ``q_v=1[v=t]`` for node tasks, otherwise ``None``."""
    if task != "node_classification":
        return None
    positions = target_node_positions(batch)
    indicator = batch.x.new_zeros((int(batch.x.size(0)), 1))
    indicator[positions] = 1.0
    return indicator


def prepare_context_batch(
    batch: Batch,
    *,
    task: str,
    structural_by_id: dict[str, Tensor] | None = None,
) -> Batch:
    """Build E_F input ``[X,q]`` with optional per-model-example ``S(G)``."""
    prepared = batch.clone()
    q = root_indicator(batch, task)
    prepared.x = batch.x if q is None else torch.cat((batch.x, q), dim=-1)
    if structural_by_id is not None:
        ids = getattr(batch, "graph_id", None)
        if ids is None or len(ids) != int(batch.num_graphs):
            raise ValueError("structural context input requires one graph_id per example")
        rows = []
        for graph_index, graph_id in enumerate(ids):
            key = str(graph_id)
            values = structural_by_id.get(key)
            if values is None:
                raise KeyError(f"no full-example structural features cached for {key!r}")
            start, end = int(batch.ptr[graph_index]), int(batch.ptr[graph_index + 1])
            if values.shape != (end - start, 3):
                raise ValueError(f"structural feature shape mismatch for {key!r}")
            rows.append(values.to(device=batch.x.device, dtype=batch.x.dtype))
        prepared.structural_features = torch.cat(rows, dim=0)
    return prepared


def prepare_rationale_features(
    batch: Batch,
    *,
    task: str,
    feature_gates: Tensor | None,
) -> Tensor:
    """Gate raw feature columns and append the never-maskable root channel."""
    raw = batch.x
    if feature_gates is not None:
        if feature_gates.ndim != 2 or feature_gates.size(0) != int(batch.num_graphs):
            raise ValueError("feature_gates must have shape [examples, raw_features]")
        if feature_gates.size(1) != raw.size(1):
            raise ValueError("feature gates must cover raw feature columns only")
        raw = raw * feature_gates[batch.batch]
    q = root_indicator(batch, task)
    return raw if q is None else torch.cat((raw, q), dim=-1)
