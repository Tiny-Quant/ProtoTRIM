"""Shared spatial-simulation geometry and gene-feature helpers.

These primitives are used by the canonical Clean Spatial generator and by the
retained ``spatial_niche_v0`` generator: hexagonal spot lattices, undirected
adjacency, all-pairs hop distances, and the count/expression model.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np

from ..config import SpatialNicheV4SimulationConfig

Edge = tuple[int, int]

#: The eight expression programs planted by the spatial simulators.
PROGRAM_NAMES = ("A", "B", "C", "D", "P", "Q", "R", "S")


def canonical_edge(u: int, v: int) -> Edge:
    """Undirected edge with a stable (smaller, larger) endpoint order."""
    return (u, v) if u < v else (v, u)


def adjacency(num_nodes: int, edges: tuple[Edge, ...]) -> tuple[tuple[int, ...], ...]:
    """Sorted neighbour lists for an undirected edge set."""
    buckets: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        buckets[u].append(v)
        buckets[v].append(u)
    return tuple(tuple(sorted(bucket)) for bucket in buckets)


def all_pairs_distances(neighbors: Sequence[Sequence[int]]) -> np.ndarray:
    """Hop distances between every pair of nodes; ``-1`` when unreachable."""
    num_nodes = len(neighbors)
    distances = np.full((num_nodes, num_nodes), -1, dtype=np.int16)
    for source in range(num_nodes):
        distances[source, source] = 0
        queue: deque[int] = deque([source])
        while queue:
            node = queue.popleft()
            for other in neighbors[node]:
                if distances[source, other] < 0:
                    distances[source, other] = distances[source, node] + 1
                    queue.append(other)
    return distances


def hex_spot_lattice(
    n_side: int, spot_pitch_um: float
) -> tuple[np.ndarray, tuple[Edge, ...]]:
    """Regular staggered spot lattice with undirected six-neighbor adjacency."""
    coords = np.empty((n_side * n_side, 2), dtype=np.float64)
    edges: set[Edge] = set()

    def node(row: int, col: int) -> int:
        return row * n_side + col

    for row in range(n_side):
        for col in range(n_side):
            index = node(row, col)
            coords[index] = (
                (col + 0.5 * (row % 2)) * spot_pitch_um,
                row * (np.sqrt(3.0) / 2.0) * spot_pitch_um,
            )
            if col + 1 < n_side:
                edges.add((index, node(row, col + 1)))
            if row + 1 < n_side:
                adjacent = (col - 1, col) if row % 2 == 0 else (col, col + 1)
                for other_col in adjacent:
                    if 0 <= other_col < n_side:
                        other = node(row + 1, other_col)
                        edges.add((min(index, other), max(index, other)))
    return coords, tuple(sorted(edges))


def gene_feature_groups(
    config: SpatialNicheV4SimulationConfig,
) -> tuple[tuple[str, ...], dict[str, tuple[int, ...]]]:
    """Gene names and program/housekeeping/background column groups."""
    names: list[str] = []
    groups: dict[str, tuple[int, ...]] = {}
    for program in PROGRAM_NAMES:
        indices = []
        for index in range(config.program_genes_per_group):
            indices.append(len(names))
            names.append(f"prog_{program}_{index:02d}")
        groups[f"prog_{program}"] = tuple(indices)
    housekeeping = []
    for index in range(config.housekeeping_genes):
        housekeeping.append(len(names))
        names.append(f"housekeeping_{index:03d}")
    groups["housekeeping"] = tuple(housekeeping)
    background = []
    for index in range(config.background_genes):
        background.append(len(names))
        names.append(f"background_{index:04d}")
    groups["background"] = tuple(background)
    return tuple(names), groups


def simulated_count_matrix(
    num_nodes: int,
    program_assignments: dict[int, tuple[str, ...]],
    config: SpatialNicheV4SimulationConfig,
    rng: np.random.Generator,
    feature_groups: dict[str, tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Negative-binomial-like counts and normalized expression for one section.

    Returns ``(counts, normalized_expression, library_sizes)``.
    """
    num_genes = config.num_genes
    log_abundance = rng.normal(0.0, config.gene_abundance_log_sd, size=num_genes)
    log_abundance += config.background_baseline_log_offset
    housekeeping = np.asarray(feature_groups["housekeeping"], dtype=np.int64)
    log_abundance[housekeeping] += (
        config.housekeeping_baseline_log_offset - config.background_baseline_log_offset
    )
    if config.dispersion_log_sd > 0.0:
        dispersion = rng.lognormal(
            mean=float(np.log(config.count_dispersion)),
            sigma=config.dispersion_log_sd,
            size=num_genes,
        )
    else:
        dispersion = np.full(num_genes, float(config.count_dispersion))
    log_rates = np.broadcast_to(log_abundance, (num_nodes, num_genes)).copy()
    for node, programs in program_assignments.items():
        for program in programs:
            columns = np.asarray(feature_groups[f"prog_{program}"], dtype=np.int64)
            log_rates[int(node), columns] += config.program_log_fold_change
    library_sizes = np.maximum(
        1,
        np.rint(
            rng.lognormal(
                mean=np.log(config.library_size_median),
                sigma=config.library_size_log_sd,
                size=num_nodes,
            )
        ),
    ).astype(np.int64)
    # Convert relative gene weights to compositional rates, then scale by
    # the intended spot-level sequencing depth.  Without this normalization
    # the total expected counts are multiplied by the sum of exp(alpha).
    weights = np.exp(log_rates)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    mean = weights * library_sizes[:, None]
    gamma = rng.gamma(shape=dispersion[None, :], scale=mean / dispersion[None, :])
    counts = rng.poisson(gamma).astype(np.int32)
    observed = np.maximum(counts.sum(axis=1, keepdims=True), 1).astype(np.float32)
    normalized = np.log1p(
        counts.astype(np.float32) / observed * float(config.normalization_target)
    ).astype(np.float32)
    return counts, normalized, library_sizes
