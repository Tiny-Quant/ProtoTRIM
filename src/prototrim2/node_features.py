"""Root and context-only structural features for six_step_v1."""

from __future__ import annotations

import networkx as nx
import torch
from torch import Tensor
from torch_geometric.data import Batch

from .encoder import target_node_positions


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
