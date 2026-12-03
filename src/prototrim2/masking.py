"""Edge-primary hard-edge masking for ProtoTRIM

The rationale variable is the unique undirected edge.  Both PyG arcs of one
undirected bond share one logit, probability, sample, and hard decision.

Training uses a virtual hard-edge path: the full graph is encoded with
per-arc straight-through gates, and pooling is restricted to rationale
endpoints.  Evaluation uses literal edge-subgraph extraction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch


@dataclass(frozen=True)
class EdgeTopology:
    """Undirected-edge bookkeeping for one collated batch.

    ``arc_uid`` maps every directed arc to its LOCAL undirected id within its
    own graph.  ``arc_graph`` gives the graph index for every directed arc.
    ``uid_*`` arrays are per undirected edge (each appears once).
    """

    arc_uid: Tensor  # [E_dir] long
    arc_graph: Tensor  # [E_dir] long
    uid_graph: Tensor  # [U_total] long
    uid_local: Tensor  # [U_total] long
    uid_src_local: Tensor  # [U_total] long
    uid_dst_local: Tensor  # [U_total] long
    uid_counts: Tensor  # [G] long CPU metadata
    num_undirected_max: int


def _graph_edge_topology(edge_index: Tensor) -> tuple[Tensor, Tensor, int]:
    """Per-graph arc->undirected-id map and undirected endpoints.

    Deterministic: undirected ids follow first-occurrence order in the graph's
    own ``edge_index``.  Self-loops map to themselves (single arc).
    """
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    key_to_uid: dict[tuple[int, int], int] = {}
    arc_uid = []
    endpoints = []
    for a, b in zip(src, dst, strict=True):
        key = (min(a, b), max(a, b))
        uid = key_to_uid.get(key)
        if uid is None:
            uid = len(key_to_uid)
            key_to_uid[key] = uid
            endpoints.append(key)
        arc_uid.append(uid)
    return (
        torch.tensor(arc_uid, dtype=torch.long, device=edge_index.device),
        torch.tensor(endpoints, dtype=torch.long, device=edge_index.device).reshape(-1, 2),
        len(key_to_uid),
    )


class EdgeTopologyCache:
    """Graph-id keyed cache of per-graph undirected topology."""

    def __init__(self) -> None:
        self._cache: dict[str, tuple[Tensor, Tensor, int]] = {}

    def get(self, graph_id: str, edge_index: Tensor) -> tuple[Tensor, Tensor, int]:
        """Return the cached topology, computing and caching on first use."""
        cached = self._cache.get(graph_id)
        if cached is None:
            cached = _graph_edge_topology(edge_index)
            self._cache[graph_id] = cached
        return cached

    def get_precomputed(self, graph_id: str) -> tuple[Tensor, Tensor, int]:
        """Return a cached topology or raise (never computes)."""
        cached = self._cache.get(graph_id)
        if cached is None:
            raise KeyError(f"topology for graph {graph_id!r} not precomputed")
        return cached

    def precompute(self, graph_id: str, edge_index: Tensor) -> None:
        if graph_id not in self._cache:
            self._cache[graph_id] = _graph_edge_topology(edge_index)


def build_batch_topology(
    cache: EdgeTopologyCache,
    graph_ids: list[str],
    batch: Batch,
) -> EdgeTopology:
    """Assemble per-batch undirected topology from cached per-graph pieces."""
    device = batch.edge_index.device

    # PyG concatenates each graph's arcs in graph order. When all local maps
    # are already cached, combine them directly instead of rescanning the
    # complete batched edge_index once for every graph.
    try:
        cached_parts = [cache.get_precomputed(graph_id) for graph_id in graph_ids]
    except KeyError:
        cached_parts = []
    if cached_parts:
        arc_uids: list[Tensor] = []
        arc_graphs: list[Tensor] = []
        uid_graph: list[Tensor] = []
        uid_local: list[Tensor] = []
        uid_src_local: list[Tensor] = []
        uid_dst_local: list[Tensor] = []
        counts: list[int] = []
        for graph, (arc_uid, endpoints, count) in enumerate(cached_parts):
            arc_uids.append(arc_uid.to(device))
            arc_graphs.append(
                torch.full((arc_uid.numel(),), graph, dtype=torch.long, device=device)
            )
            uid_graph.append(torch.full((count,), graph, dtype=torch.long, device=device))
            uid_local.append(torch.arange(count, dtype=torch.long, device=device))
            uid_src_local.append(endpoints[:, 0].to(device))
            uid_dst_local.append(endpoints[:, 1].to(device))
            counts.append(count)
        return EdgeTopology(
            arc_uid=torch.cat(arc_uids),
            arc_graph=torch.cat(arc_graphs),
            uid_graph=torch.cat(uid_graph),
            uid_local=torch.cat(uid_local),
            uid_src_local=torch.cat(uid_src_local),
            uid_dst_local=torch.cat(uid_dst_local),
            uid_counts=torch.tensor(counts, dtype=torch.long),
            num_undirected_max=max(counts) if counts else 0,
        )

    arc_uids: list[Tensor] = []
    arc_graphs: list[Tensor] = []
    uid_graph: list[Tensor] = []
    uid_local: list[Tensor] = []
    uid_src_local: list[Tensor] = []
    uid_dst_local: list[Tensor] = []
    counts: list[int] = []
    for graph, gid in enumerate(graph_ids):
        # Extract edges whose source node belongs to this graph.
        edge_mask = batch.batch[batch.edge_index[0]] == graph
        local_edges = batch.edge_index[:, edge_mask]
        # Relabel node indices to local 0..n-1 for this graph.
        node_start = int(batch.ptr[graph])
        local_edges = local_edges - node_start
        arc_uid, endpoints, count = cache.get(gid, local_edges)
        arc_uids.append(arc_uid)
        arc_graphs.append(torch.full((arc_uid.size(0),), graph, dtype=torch.long, device=device))
        local = torch.arange(count, dtype=torch.long, device=device)
        uid_graph.append(torch.full((count,), graph, dtype=torch.long, device=device))
        uid_local.append(local)
        uid_src_local.append(endpoints[:, 0])
        uid_dst_local.append(endpoints[:, 1])
        counts.append(int(count))
    return EdgeTopology(
        arc_uid=torch.cat(arc_uids).to(device),
        arc_graph=torch.cat(arc_graphs).to(device),
        uid_graph=torch.cat(uid_graph).to(device),
        uid_local=torch.cat(uid_local).to(device),
        uid_src_local=torch.cat(uid_src_local).to(device),
        uid_dst_local=torch.cat(uid_dst_local).to(device),
        uid_counts=torch.tensor(counts, dtype=torch.long),
        num_undirected_max=max(counts) if counts else 0,
    )


def logistic_noise(reference: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Logistic noise ``log u - log(1-u)`` matching the GSAT convention."""
    if generator is None:
        u = torch.empty_like(reference).uniform_(1e-10, 1.0 - 1e-10)
    else:
        u = torch.empty_like(reference)
        u.uniform_(1e-10, 1.0 - 1e-10, generator=generator)
    return torch.log(u) - torch.log1p(-u)


def gumbel_sigmoid_sample(
    logits: Tensor,
    tau: float,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(y, b, b_st)``: soft sample, hard membership, ST value.

    ``y = sigmoid((logits + noise)/tau)``; ``b = 1[y>0.5]``;
    ``b_st = b + y - stopgrad(y)`` — forward value exactly ``b``.
    """
    if float(tau) <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    noise = logistic_noise(logits, generator)
    y = torch.sigmoid((logits + noise) / float(tau))
    b = (y > 0.5).to(y.dtype)
    b_st = b + y - y.detach()
    return y, b, b_st


def deterministic_membership(logits: Tensor) -> Tensor:
    """Eval rule: ``b_e = 1[sigma(logit) > 0.5]``."""
    return (torch.sigmoid(logits) > 0.5).to(logits.dtype) # FIXME: Magic number?


def mass_matched_topk_mask(p: Tensor, valid_e: Tensor, min_edges: int = 1) -> Tensor:
    """Deterministic mass-matched rationale: retain the ``k`` highest-probability edges.

    ``k = max(min_edges, floor(sum_e p_e + 0.5))``; ties break by stable
    descending sort to lower edge id.

    ``min_edges=1`` is the graph-classification rule: a graph-level readout of
    an empty edge set is not defined, so at least one edge is always retained.
    ``min_edges=0`` is the node-classification rule: the target node is an
    anchor whose readout h_t remains defined with zero retained edges, so a
    target-only rationale is a legitimate explanation.
    """
    if p.shape != valid_e.shape:
        raise ValueError("p and valid_e must share a shape")
    if min_edges not in (0, 1):
        raise ValueError(f"min_edges must be 0 or 1, got {min_edges}")
    m = valid_e.sum(dim=-1)
    m_p = (p * valid_e).sum(dim=-1)
    k = torch.floor(m_p.to(torch.float64) + 0.5).long().clamp(min=int(min_edges))
    k = torch.minimum(k, m)
    masked = p.masked_fill(~valid_e, float("-inf"))
    order = torch.argsort(masked, dim=-1, descending=True, stable=True)
    ranks = torch.argsort(order, dim=-1)
    return valid_e & (ranks < k.unsqueeze(-1))

# FIXME: Is this a good idea?
def empty_graph_fallback(
    b: Tensor,
    logits: Tensor,
    valid: Tensor,
) -> tuple[Tensor, Tensor | int]:
    """If a graph selects no edge, retain its single highest-logit edge."""
    empty = (b.sum(dim=-1) == 0) & valid.any(dim=-1)
    if b.device.type == "cpu" and not bool(empty.any()):
        return b, 0
    masked = logits.masked_fill(~valid, float("-inf"))
    top = masked.argmax(dim=-1)
    onehot = torch.zeros_like(b)
    onehot.scatter_(-1, top.unsqueeze(-1), 1.0)
    fixed = torch.where(empty.unsqueeze(-1), onehot, b)
    return fixed, empty.sum()


def endpoint_membership(
    b: Tensor,
    y: Tensor,
    topo: EdgeTopology,
    n_max: int,
) -> tuple[Tensor, Tensor]:
    """Compute hard ``c_v`` and soft ``q_v`` per graph.

    ``b``/``y`` are dense ``[G, U_max]``.  Returns dense ``(c, q)`` of shape
    ``[G, n_max]``.
    """
    num_graphs = int(b.size(0))
    device = b.device
    num_edges = int(b.size(1))
    incidence_elements = num_graphs * int(n_max) * num_edges
    if incidence_elements <= 2_000_000:
        flat_indices = topo.uid_graph * num_edges + topo.uid_local
        source = torch.zeros(num_graphs * num_edges, dtype=torch.long, device=device)
        target = torch.zeros_like(source)
        if flat_indices.numel():
            source.index_copy_(0, flat_indices, topo.uid_src_local)
            target.index_copy_(0, flat_indices, topo.uid_dst_local)
        valid = torch.zeros(num_graphs * num_edges, dtype=torch.bool, device=device)
        if flat_indices.numel():
            valid.index_fill_(0, flat_indices, True)
        nodes = torch.arange(n_max, device=device).view(1, n_max, 1)
        incidence = (
            nodes.eq(source.view(num_graphs, 1, num_edges))
            | nodes.eq(target.view(num_graphs, 1, num_edges))
        ) & valid.view(num_graphs, 1, num_edges)
        hard = (incidence & (b > 0.5).unsqueeze(1)).any(dim=-1)
        factors = torch.where(
            incidence,
            1.0 - y.to(torch.float32).unsqueeze(1),
            torch.ones((num_graphs, n_max, num_edges), dtype=torch.float32, device=device),
        )
        return hard.to(torch.float32), 1.0 - factors.prod(dim=-1)

    edge_counts = topo.uid_counts.detach().cpu().tolist()
    nodes = torch.arange(n_max, device=device).unsqueeze(1)
    hard_by_graph: list[Tensor] = []
    soft_by_graph: list[Tensor] = []
    edge_offset = 0
    for graph, edge_count in enumerate(edge_counts):
        edge_end = edge_offset + edge_count
        hard_edges = b[graph, :edge_count] > 0.5
        soft_edges = y[graph, :edge_count].to(torch.float32)
        source = topo.uid_src_local[edge_offset:edge_end]
        target = topo.uid_dst_local[edge_offset:edge_end]

        if edge_count == 0:
            incidence = torch.zeros((n_max, 0), dtype=torch.bool, device=device)
        else:
            # The OR makes a self-loop one incidence, not two endpoint factors.
            incidence = nodes.eq(source.unsqueeze(0)) | nodes.eq(target.unsqueeze(0))

        hard_by_graph.append((incidence & hard_edges.unsqueeze(0)).any(dim=1).to(torch.float32))
        factors = torch.where(
            incidence,
            1.0 - soft_edges.unsqueeze(0),
            torch.ones((n_max, edge_count), dtype=torch.float32, device=device),
        )
        soft_by_graph.append(1.0 - factors.prod(dim=1))
        edge_offset = edge_end

    if not num_graphs:
        empty = torch.zeros((0, n_max), dtype=torch.float32, device=device)
        return empty, empty
    return torch.stack(hard_by_graph), torch.stack(soft_by_graph)


def target_reachability(
    b: Tensor,
    topo: EdgeTopology,
    target_local: Tensor,
    n_max: int,
) -> Tensor:
    """Dense ``[G, n_max]`` mask of nodes reachable from the target via kept edges.

    The target itself is always reachable.  Reachability is computed on the
    rationale graph only: an omitted edge never propagates.
    """
    num_graphs = int(b.size(0))
    device = b.device
    keep = (b[topo.uid_graph, topo.uid_local] > 0.5).detach().cpu().tolist()
    graphs = topo.uid_graph.detach().cpu().tolist()
    sources = topo.uid_src_local.detach().cpu().tolist()
    targets = topo.uid_dst_local.detach().cpu().tolist()
    target_nodes = target_local.detach().reshape(-1).cpu().tolist()
    adjacency = [[[] for _ in range(n_max)] for _ in range(num_graphs)]
    for selected, graph, source, target in zip(keep, graphs, sources, targets, strict=True):
        if selected:
            adjacency[graph][source].append(target)
            adjacency[graph][target].append(source)

    reachable_by_graph: list[Tensor] = []
    for graph, target in enumerate(target_nodes):
        reachable = [False] * n_max
        pending = [int(target)]
        while pending:
            node = pending.pop()
            if reachable[node]:
                continue
            reachable[node] = True
            pending.extend(adjacency[graph][node])
        reachable_by_graph.append(torch.tensor(reachable, dtype=torch.bool, device=device))
    if not num_graphs:
        return torch.zeros((0, n_max), dtype=torch.bool, device=device)
    return torch.stack(reachable_by_graph)


def target_anchor_diagnostics(
    b: Tensor,
    topo: EdgeTopology,
    target_local: Tensor,
    n_max: int,
) -> dict[str, Any]:
    """Node-task rationale diagnostics around the target anchor.

    ``target_isolated_rate``
        fraction of examples whose rationale retains no edge incident to the
        target.  The prediction is then made from the target's own features
        alone, which is a legitimate but notable explanation.
    ``unreachable_edge_fraction``
        fraction of retained edges that lie outside the target's connected
        component of the rationale, and therefore cannot influence h_t.
    """
    num_graphs = int(b.size(0))
    device = b.device
    kept = b[topo.uid_graph, topo.uid_local] > 0.5
    kept_graphs = topo.uid_graph[kept]
    src_local = topo.uid_src_local[kept]
    dst_local = topo.uid_dst_local[kept]
    has_incident = torch.zeros(num_graphs, dtype=torch.bool, device=device)
    for graph in range(num_graphs):
        local = kept_graphs == graph
        target = target_local.reshape(-1)[graph]
        has_incident[graph] = ((src_local[local] == target) | (dst_local[local] == target)).any()

    reachable = target_reachability(b, topo, target_local, n_max)
    total_kept = int(kept.sum())
    if total_kept == 0:
        unreachable_fraction = 0.0
    else:
        graph_for_kept = kept_graphs
        edge_reachable = reachable[graph_for_kept, src_local]
        unreachable_fraction = float((~edge_reachable).sum()) / float(total_kept)

    return {
        "target_isolated_rate": float((~has_incident).sum()) / max(num_graphs, 1),
        "target_isolated_by_example": (~has_incident).detach().cpu().tolist(),
        "unreachable_edge_fraction": unreachable_fraction,
    }


def role_node_mass(
    validity: Tensor,
    *,
    membership: Tensor | None = None,
    anchors_local: Tensor | None = None,
) -> Tensor:
    """Rationale participation mass per node.

    ``validity`` is dense ``[G, N_max]``.  For a **full** role the mass is
    exactly the validity indicator.  For a **structurally masked** role it is
    the endpoint-membership weight ``membership`` (``c_v^ST`` in training,
    hard ``c_v`` at evaluation), restricted to valid nodes.  A node-task
    target anchor always carries mass ``1`` even when the rationale retains
    no incident edge.

    Nodes outside the rationale carry mass ``0`` and are therefore inert in
    any transport problem, which is what makes the training (virtual, full
    node set) and evaluation (literal, rationale node set) representations
    describe the same measure.
    """
    base = validity.to(torch.float32)
    mass = base if membership is None else membership.to(base.dtype) * base
    if anchors_local is not None:
        anchors_local = anchors_local.reshape(-1)
        rows = torch.arange(int(mass.size(0)), device=mass.device)
        one = torch.ones(int(mass.size(0)), device=mass.device, dtype=mass.dtype)
        mass = mass.index_put((rows, anchors_local), one)
    return mass


def rationale_geodesic_cost(
    b: Tensor,
    topo: EdgeTopology,
    n_max: int,
    *,
    max_hops: int,
) -> Tensor:
    """Normalized capped geodesic structure cost of the rationale.

        C_uv = min(sp(u, v), H) / H ,   C_uu = 0 ,
        sp(u, v) = inf  or  sp(u, v) > H   =>   C_uv = 1

    ``b`` is the dense ``[G, U_max]`` HARD unique-edge decision; ``sp`` is the
    hop distance in the resulting rationale graph.  Dense min-plus closure by
    repeated squaring: ``ceil(log2(H))`` squarings suffice because distances
    are capped at ``H``.

    The cap is a single global constant so ``C_I`` and ``C_P`` share a scale
    and the entrywise ``L(C_I, C_P)`` comparison is meaningful.  Both
    unreachable and beyond-cap pairs collapse to exactly ``1.0``, so no
    non-finite value ever reaches the Gromov-Wasserstein term.

    Computed from the hard mask and therefore detached: the GW term carries no
    gradient to the edge masker (accepted Phase-1 consequence of C8).
    """
    if max_hops < 1:
        raise ValueError(f"max_hops must be >= 1, got {max_hops}")
    num_graphs = int(b.size(0))
    device = b.device
    cap = float(max_hops)
    big = cap + 1.0  # any value > cap collapses to 1.0 after normalisation

    with torch.no_grad():
        distance = torch.full((num_graphs, n_max, n_max), big, device=device)
        diagonal = torch.arange(n_max, device=device)
        distance[:, diagonal, diagonal] = 0.0

        kept = b[topo.uid_graph, topo.uid_local] > 0.5
        graph = topo.uid_graph[kept]
        src = topo.uid_src_local[kept]
        dst = topo.uid_dst_local[kept]
        if graph.numel() > 0:
            distance[graph, src, dst] = 1.0
            distance[graph, dst, src] = 1.0

        # Min-plus squaring: D <- min_k (D[.,k] + D[k,.]).
        squarings = max(1, math.ceil(math.log2(max(max_hops, 2))))
        for _ in range(squarings):
            combined = (distance.unsqueeze(-1) + distance.unsqueeze(-3)).amin(dim=-2)
            updated = torch.minimum(distance, combined)
            if bool(torch.equal(updated, distance)):
                break
            distance = updated

        return (distance.clamp_max(cap) / cap).clamp(0.0, 1.0)


def build_rationale_batch(
    batch: Batch,
    keep_arcs: Tensor,
    anchors: Tensor | None = None,
) -> Batch:
    """Physically materialize the edge-selected subgraph batch.

    ``keep_arcs`` is a bool mask over DIRECTED arcs; both arcs of a selected
    undirected edge must be kept.  Retained nodes are exactly the endpoints of
    retained arcs, plus the anchor when one is given; nodes are relabeled
    contiguously; features and graph labels are preserved.

    ``anchors`` is an optional ``[G]`` long tensor of flat target-node
    positions (node-classification only).  The anchor is always retained even
    when no retained edge touches it, and ``target_node_index`` is remapped to
    the new numbering.  This is the target-anchor invariant: masking may remove
    every explanatory neighbour, but it may not make h_t undefined.
    """
    if keep_arcs.dtype != torch.bool:
        raise ValueError("keep_arcs must be a boolean mask over directed arcs")
    kept = batch.edge_index[:, keep_arcs]
    num_graphs = int(batch.num_graphs)
    device = batch.x.device
    if anchors is not None:
        anchors = anchors.reshape(-1)
        if int(anchors.numel()) != num_graphs:
            raise ValueError("anchors must provide exactly one target per example")

    per_graph_out: list[Data] = []
    for g in range(num_graphs):
        node_start = int(batch.ptr[g])
        node_end = int(batch.ptr[g + 1])
        g_mask = batch.batch[kept[0]] == g
        g_kept = kept[:, g_mask]
        endpoints = g_kept.reshape(-1)
        if anchors is not None:
            endpoints = torch.cat([endpoints, anchors[g].reshape(1)])
        if endpoints.numel() == 0:
            raise ValueError(f"graph {g} retained no nodes; empty-graph fallback missing")
        local_old = endpoints.unique()
        old_to_new = torch.full((node_end - node_start,), -1, dtype=torch.long, device=device)
        old_to_new[local_old - node_start] = torch.arange(local_old.size(0), device=device)
        new_edge_index = (
            old_to_new[g_kept - node_start]
            if g_kept.numel() > 0
            else torch.zeros((2, 0), dtype=torch.long, device=device)
        )
        kwargs_g: dict[str, Any] = {
            "x": batch.x[local_old],
            "edge_index": new_edge_index,
        }
        if hasattr(batch, "y") and batch.y is not None:
            kwargs_g["y"] = batch.y[g].reshape(-1)
        if hasattr(batch, "edge_attr") and batch.edge_attr is not None:
            kwargs_g["edge_attr"] = (
                batch.edge_attr[keep_arcs][g_mask]
                if g_kept.numel() > 0
                else batch.edge_attr.new_zeros((0, batch.edge_attr.size(1)))
            )
        if hasattr(batch, "candidate_ordinal") and batch.candidate_ordinal is not None:
            kwargs_g["candidate_ordinal"] = batch.candidate_ordinal[g].reshape(-1)
        if hasattr(batch, "graph_id") and batch.graph_id is not None:
            kwargs_g["graph_id"] = batch.graph_id[g]
        if anchors is not None:
            new_target = int(old_to_new[int(anchors[g]) - node_start])
            if new_target < 0:
                raise RuntimeError(
                    f"graph {g} dropped its target node; the anchor invariant is broken"
                )
            kwargs_g["target_node_index"] = torch.tensor(
                [new_target], dtype=torch.long, device=device
            )
        per_graph_out.append(Data(**kwargs_g))

    return Batch.from_data_list(per_graph_out)


class EdgeMasker(nn.Module):
    """Independent edge scorer over endpoint-derived representation ``r_uv``."""

    def __init__(
        self,
        node_dim: int,
        hidden_dim: int = 64,
        init_retention: float = 0.9,
    ) -> None:
        super().__init__()
        self.edge_dim = 2 * int(node_dim)
        input_dim = self.edge_dim
        self.input_dim = input_dim
        self.norm_edge = nn.LayerNorm(self.edge_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        final = self.net[-1]
        nn.init.zeros_(final.weight)
        nn.init.constant_(final.bias, math.log(init_retention / (1.0 - init_retention)))

    def forward(self, r_e: Tensor) -> Tensor:
        """Score edges from endpoint representations only."""
        if int(r_e.size(-1)) != self.edge_dim:
            raise ValueError(f"r_e must have width {self.edge_dim}, got {int(r_e.size(-1))}")
        return self.net(self.norm_edge(r_e)).squeeze(-1)


def edge_representations(
    h_dense: Tensor,
    topo: EdgeTopology,
) -> tuple[Tensor, Tensor]:
    """Symmetric undirected edge representations ``[G, U_max, 2D]`` + validity.

    ``h_dense`` is detached dense context ``[G, N_max, D]``.  The representation
    ``[h_u + h_v, |h_u - h_v|]`` is orientation-invariant.
    """
    graph = topo.uid_graph
    h_u = h_dense[graph, topo.uid_src_local]
    h_v = h_dense[graph, topo.uid_dst_local]
    r = torch.cat([h_u + h_v, (h_u - h_v).abs()], dim=-1)
    num_graphs = int(h_dense.size(0))
    u_max = int(topo.num_undirected_max)
    width = int(r.size(-1))
    dense = torch.zeros(num_graphs, u_max, width, device=h_dense.device, dtype=h_dense.dtype)
    flat_idx = graph * u_max + topo.uid_local
    dense.view(num_graphs * u_max, width).index_copy_(0, flat_idx, r)
    valid = torch.zeros(num_graphs, u_max, dtype=torch.bool, device=h_dense.device)
    valid.view(-1)[flat_idx] = True
    return dense, valid


def arc_gates_from_undirected(
    b_st: Tensor,
    topo: EdgeTopology,
) -> Tensor:
    """Map per-graph undirected ST gates ``[G, U_max]`` to per-arc gates.

    ``b_st`` is dense over undirected edges; the returned tensor has one value
    per directed arc in the original batch.
    """
    return b_st[topo.arc_graph, topo.arc_uid]


def pool_selected_nodes(
    node_embeddings: Tensor,
    validity: Tensor,
    weight: Tensor,
    batch_index: Tensor,
) -> Tensor:
    """Sum-readout over nodes with per-node ST pool weights.

    ``node_embeddings`` dense ``[G, N_max, D]``; ``validity`` ``[G, N_max]``;
    ``weight`` flat ``[N_total]`` aligned with ``batch_index``.  The forward
    value is exactly the sum over selected nodes when ``weight`` is the ST pool
    weight.
    """
    weight_dense = to_dense_batch(weight.unsqueeze(-1), batch_index)[0]
    return (node_embeddings * weight_dense).sum(dim=1)
