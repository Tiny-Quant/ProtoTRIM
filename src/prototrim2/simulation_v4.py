"""Spatial simulation v4: distributed and role-coded convergent motifs.

The structural mechanisms are the validated Build 1.1 designs:

* Archetype A (distributed): four branches in two disjoint adjacent pairs,
  four dedicated second-hop spots, and an unordered partition of P,Q,R,S.
* Archetype B (convergent): a shared hub attached to two branches, plus two
  dedicated nonhub spots.  Every example contains the candidate pairs
  {P,Q}, {P,R}, and {P,S}; the class is the pair occupying the hub.

Expression is generated once per physical spot, so overlapping ego-graphs see
the same tissue-level vector.  Targets are separated by at least
``min_target_distance`` graph hops and motif nodes are never reused.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

import numpy as np

from .config import SpatialNicheV4SimulationConfig
from .simulation import _adjacency
from .simulation_visium import _hex_spot_graph

Edge = tuple[int, int]
PROGRAM_NAMES = ("A", "B", "C", "D", "P", "Q", "R", "S")
FIRST_HOP = PROGRAM_NAMES[:4]
SECOND_HOP = PROGRAM_NAMES[4:]
PROGRAM_INDEX = {name: index for index, name in enumerate(PROGRAM_NAMES)}
B_HUB_PAIRS: tuple[tuple[str, str], ...] = (("P", "Q"), ("P", "R"), ("P", "S"))
B_NONHUB_PAIRS: tuple[tuple[tuple[str, str], ...], ...] = tuple(
    tuple(pair for pair in B_HUB_PAIRS if pair != hub) for hub in B_HUB_PAIRS
)


def canonical_edge(u: int, v: int) -> Edge:
    return (u, v) if u < v else (v, u)


@dataclass(frozen=True)
class V4Gadget:
    archetype: str
    target: int
    branches: tuple[int, int, int, int]  # a,b,c,d
    spots: tuple[int, ...]  # A: four spots; B: (hub, c_spot, d_spot)

    @property
    def a(self) -> int:
        return self.branches[0]

    @property
    def b(self) -> int:
        return self.branches[1]

    @property
    def c(self) -> int:
        return self.branches[2]

    @property
    def d(self) -> int:
        return self.branches[3]

    @property
    def hub(self) -> int | None:
        return self.spots[0] if self.archetype == "convergent" else None

    @property
    def c_spot(self) -> int | None:
        return self.spots[1] if self.archetype == "convergent" else None

    @property
    def d_spot(self) -> int | None:
        return self.spots[2] if self.archetype == "convergent" else None

    @property
    def motif_nodes(self) -> tuple[int, ...]:
        return (self.target, *self.branches, *self.spots)


@dataclass(frozen=True)
class V4TargetRecord:
    node_id: int
    domain: int
    archetype: str
    branches: tuple[int, int, int, int]
    spots: tuple[int, ...]
    hub: int | None
    c_spot: int | None
    d_spot: int | None
    motif_edges: tuple[Edge, ...]
    routing_edges: tuple[Edge, ...]
    side_h_edges: tuple[Edge, ...]
    side_k_edges: tuple[Edge, ...]
    grouping_edges: tuple[Edge, ...]
    hub_edges: tuple[Edge, ...]
    nonhub_edges: tuple[Edge, ...]
    class_path_edges: tuple[Edge, ...]
    alternative_edges: tuple[Edge, ...]
    informative_nodes: tuple[int, ...]
    node_roles: tuple[tuple[int, str], ...]
    program_assignments: tuple[tuple[int, tuple[str, ...]], ...]

    def as_json(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "domain": self.domain,
            "archetype": self.archetype,
            "branches": list(self.branches),
            "spots": list(self.spots),
            "hub": self.hub,
            "c_spot": self.c_spot,
            "d_spot": self.d_spot,
            "motif_edges": [list(edge) for edge in self.motif_edges],
            "routing_edges": [list(edge) for edge in self.routing_edges],
            "side_h_edges": [list(edge) for edge in self.side_h_edges],
            "side_k_edges": [list(edge) for edge in self.side_k_edges],
            "grouping_edges": [list(edge) for edge in self.grouping_edges],
            "hub_edges": [list(edge) for edge in self.hub_edges],
            "nonhub_edges": [list(edge) for edge in self.nonhub_edges],
            "class_path_edges": [list(edge) for edge in self.class_path_edges],
            "alternative_edges": [list(edge) for edge in self.alternative_edges],
            "informative_nodes": list(self.informative_nodes),
            "node_roles": [[node, role] for node, role in self.node_roles],
            "program_assignments": [
                [node, list(programs)] for node, programs in self.program_assignments
            ],
        }


@dataclass(frozen=True)
class SpatialNicheV4Section:
    section_id: str
    section_seed: int
    coords: np.ndarray
    domains: np.ndarray
    counts: np.ndarray
    expression: np.ndarray
    gene_names: tuple[str, ...]
    feature_groups: dict[str, tuple[int, ...]]
    edges: tuple[Edge, ...]
    neighbors: tuple[tuple[int, ...], ...]
    targets: tuple[V4TargetRecord, ...]
    library_sizes: np.ndarray
    observed_library_sizes: np.ndarray
    config: SpatialNicheV4SimulationConfig
    packing_attempts_used: int

    @property
    def num_nodes(self) -> int:
        return int(self.coords.shape[0])

    @property
    def num_genes(self) -> int:
        return len(self.gene_names)

    @property
    def edge_set(self) -> frozenset[Edge]:
        return frozenset(self.edges)

    def arc_index(self) -> np.ndarray:
        if not self.edges:
            return np.zeros((2, 0), dtype=np.int64)
        array = np.asarray(self.edges, dtype=np.int64)
        return np.concatenate([array.T, array[:, ::-1].T], axis=1)

    def data_hash(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(self.section_id.encode("utf-8"))
        hasher.update(np.ascontiguousarray(self.coords, dtype=np.float64).tobytes())
        hasher.update(np.ascontiguousarray(self.domains, dtype=np.int64).tobytes())
        hasher.update(np.ascontiguousarray(self.counts, dtype=np.int32).tobytes())
        hasher.update(np.ascontiguousarray(self.expression, dtype=np.float32).tobytes())
        hasher.update(np.ascontiguousarray(self.library_sizes, dtype=np.int64).tobytes())
        hasher.update(np.ascontiguousarray(self.observed_library_sizes, dtype=np.int64).tobytes())
        hasher.update(json.dumps(self.gene_names).encode("utf-8"))
        hasher.update(json.dumps(asdict(self.config), sort_keys=True).encode("utf-8"))
        hasher.update(json.dumps([list(edge) for edge in self.edges]).encode("utf-8"))
        hasher.update(
            json.dumps([target.as_json() for target in self.targets], sort_keys=True).encode(
                "utf-8"
            )
        )
        return hasher.hexdigest()[:16]

    def target_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for target in self.targets:
            key = f"domain_{target.domain}:{target.archetype}"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def program_counts(self) -> dict[str, int]:
        counts = {name: 0 for name in PROGRAM_NAMES}
        for target in self.targets:
            for _, programs in target.program_assignments:
                for program in programs:
                    counts[program] += 1
        return counts

    def metadata(self) -> dict[str, Any]:
        return {
            "generator": "spatial_niche_v4",
            "section_id": self.section_id,
            "section_seed": self.section_seed,
            "num_nodes": self.num_nodes,
            "num_edges": len(self.edges),
            "num_genes": self.num_genes,
            "gene_names": list(self.gene_names),
            "feature_groups": {
                name: list(indices) for name, indices in self.feature_groups.items()
            },
            "num_domains": int(self.config.num_domains),
            "num_targets": len(self.targets),
            "target_counts": self.target_counts(),
            "program_counts": self.program_counts(),
            "packing_attempts_used": self.packing_attempts_used,
            "expression_summary": {
                "mean": float(self.expression.mean()),
                "sd": float(self.expression.std()),
                "min": float(self.expression.min()),
                "max": float(self.expression.max()),
                "q05": float(np.quantile(self.expression, 0.05)),
                "q50": float(np.quantile(self.expression, 0.50)),
                "q95": float(np.quantile(self.expression, 0.95)),
                "finite": bool(np.isfinite(self.expression).all()),
            },
            "library_size_summary": {
                "expected_mean": float(self.library_sizes.mean()),
                "expected_median": float(np.median(self.library_sizes)),
                "observed_mean": float(self.observed_library_sizes.mean()),
                "observed_median": float(np.median(self.observed_library_sizes)),
                "observed_q05": float(np.quantile(self.observed_library_sizes, 0.05)),
                "observed_q95": float(np.quantile(self.observed_library_sizes, 0.95)),
            },
            "data_hash": self.data_hash(),
        }


class PackingError(RuntimeError):
    """Raised when balanced motif packing cannot satisfy the separation rule."""


def gene_features_v4(
    config: SpatialNicheV4SimulationConfig,
) -> tuple[tuple[str, ...], dict[str, tuple[int, ...]]]:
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


def _adjacent_pairs(
    nodes: Sequence[int], neighbors: Sequence[Sequence[int]]
) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for left in range(len(nodes)):
        for right in range(left + 1, len(nodes)):
            if nodes[right] in neighbors[nodes[left]]:
                pairs.append((nodes[left], nodes[right]))
    return pairs


def enumerate_gadgets(
    coords: np.ndarray, edges: Sequence[Edge]
) -> tuple[list[V4Gadget], list[V4Gadget]]:
    """Enumerate clean distributed and convergent four-branch gadgets."""
    neighbors = _adjacency(int(coords.shape[0]), edges)
    distributed: list[V4Gadget] = []
    convergent: list[V4Gadget] = []
    for target, ring_raw in enumerate(neighbors):
        ring = tuple(ring_raw)
        ring_set = set(ring)
        if len(ring) < 4:
            continue
        for branches in combinations(ring, 4):
            adjacent_pairs = _adjacent_pairs(branches, neighbors)
            if not adjacent_pairs:
                continue
            distributed_geometry = False
            if len(adjacent_pairs) == 2:
                (p0, p1), (p2, p3) = adjacent_pairs
                distributed_geometry = {p0, p1}.isdisjoint({p2, p3})
            for a, b in adjacent_pairs:
                others = [branch for branch in branches if branch not in (a, b)]
                c, d = others[0], others[1]

                candidates: list[list[int]] = []
                for branch in (a, b, c, d):
                    candidates.append(
                        [
                            spot
                            for spot in neighbors[branch]
                            if spot != target
                            and spot not in ring_set
                            and all(
                                spot not in neighbors[other]
                                for other in (a, b, c, d)
                                if other != branch
                            )
                        ]
                    )
                if distributed_geometry and all(candidates):
                    found: tuple[int, int, int, int] | None = None
                    for ua in candidates[0]:
                        for ub in candidates[1]:
                            if ub == ua or ub in neighbors[ua]:
                                continue
                            for uc in candidates[2]:
                                if uc in (ua, ub):
                                    continue
                                if uc in neighbors[ua] or uc in neighbors[ub]:
                                    continue
                                for ud in candidates[3]:
                                    if ud in (ua, ub, uc):
                                        continue
                                    if any(ud in neighbors[spot] for spot in (ua, ub, uc)):
                                        continue
                                    found = (ua, ub, uc, ud)
                                    break
                                if found is not None:
                                    break
                            if found is not None:
                                break
                        if found is not None:
                            break
                    if found is not None:
                        distributed.append(V4Gadget("distributed", target, (a, b, c, d), found))

                if c in neighbors[a] or c in neighbors[b]:
                    continue
                hubs = [
                    spot
                    for spot in neighbors[a]
                    if spot in neighbors[b] and spot != target and spot not in ring_set
                ]
                for hub in hubs:
                    if any(hub in neighbors[other] for other in ring if other not in (a, b)):
                        continue
                    if hub in neighbors[c] or hub in neighbors[d]:
                        continue

                    def dedicated(
                        branch: int,
                        *,
                        target: int = target,
                        ring_set: set[int] = ring_set,
                        ring: tuple[int, ...] = ring,
                        a: int = a,
                        b: int = b,
                        hub: int = hub,
                    ) -> list[int]:
                        return [
                            spot
                            for spot in neighbors[branch]
                            if spot != target
                            and spot not in ring_set
                            and spot not in neighbors[a]
                            and spot not in neighbors[b]
                            and spot not in neighbors[hub]
                            and all(
                                spot not in neighbors[other] for other in ring if other != branch
                            )
                        ]

                    c_spots = dedicated(c)
                    d_spots = dedicated(d)
                    found_conv: tuple[int, int, int] | None = None
                    for c_spot in c_spots:
                        for d_spot in d_spots:
                            if c_spot == d_spot or d_spot in neighbors[c_spot]:
                                continue
                            found_conv = (hub, c_spot, d_spot)
                            break
                        if found_conv is not None:
                            break
                    if found_conv is not None:
                        convergent.append(V4Gadget("convergent", target, (a, b, c, d), found_conv))
                        break
    return distributed, convergent


def _all_distances(neighbors: Sequence[Sequence[int]]) -> np.ndarray:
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


def _greedy_select(
    pool: Sequence[V4Gadget],
    count: int,
    selected_targets: set[int],
    selected_nodes: set[int],
    distances: np.ndarray,
    min_distance: int,
    rng: np.random.Generator,
) -> list[V4Gadget]:
    order = rng.permutation(len(pool))
    chosen: list[V4Gadget] = []
    for index in order:
        gadget = pool[int(index)]
        if gadget.target in selected_targets:
            continue
        if any(
            int(distances[gadget.target, target]) < min_distance for target in selected_targets
        ):
            continue
        nodes = set(gadget.motif_nodes)
        if nodes & selected_nodes:
            continue
        chosen.append(gadget)
        selected_targets.add(gadget.target)
        selected_nodes.update(nodes)
        if len(chosen) == count:
            break
    return chosen


def _select_gadgets(
    distributed: Sequence[V4Gadget],
    convergent: Sequence[V4Gadget],
    config: SpatialNicheV4SimulationConfig,
    rng: np.random.Generator,
    distances: np.ndarray,
) -> tuple[list[V4Gadget], list[V4Gadget], int]:
    per_arch = config.num_domains * config.targets_per_scenario
    best = (0, 0)
    for attempt in range(1, config.packing_attempts + 1):
        selected_targets: set[int] = set()
        selected_nodes: set[int] = set()
        pools = [distributed, convergent]
        rng.shuffle(pools)  # type: ignore[arg-type]
        chosen_by_arch: dict[str, list[V4Gadget]] = {}
        for pool in pools:
            archetype = "distributed" if pool is distributed else "convergent"
            chosen = _greedy_select(
                pool,
                per_arch,
                selected_targets,
                selected_nodes,
                distances,
                config.min_target_distance,
                rng,
            )
            chosen_by_arch[archetype] = chosen
            best = (
                max(best[0], len(chosen_by_arch.get("distributed", []))),
                max(best[1], len(chosen_by_arch.get("convergent", []))),
            )
            if len(chosen) < per_arch:
                break
        else:
            return (
                chosen_by_arch["distributed"],
                chosen_by_arch["convergent"],
                attempt,
            )
    raise PackingError(
        "could not pack balanced motifs: "
        f"requested {per_arch} per archetype, best found {best}; "
        f"n_side={config.n_side}, target distance={config.min_target_distance}"
    )


def _assign_programs(
    gadget: V4Gadget,
    domain: int,
    rng: np.random.Generator,
) -> tuple[Any, ...]:
    first_hop = list(FIRST_HOP)
    rng.shuffle(first_hop)
    assignments: dict[int, tuple[str, ...]] = {
        branch: (program,) for branch, program in zip(gadget.branches, first_hop, strict=True)
    }
    routing = tuple(canonical_edge(gadget.target, branch) for branch in gadget.branches)

    if gadget.archetype == "distributed":
        partitions = (
            (("P", "Q"), ("R", "S")),
            (("P", "R"), ("Q", "S")),
            (("P", "S"), ("Q", "R")),
        )
        side_h, side_k = partitions[domain]
        if rng.random() < 0.5:
            side_h, side_k = side_k, side_h
        h_first, h_second = side_h
        k_first, k_second = side_k
        if rng.random() < 0.5:
            h_first, h_second = h_second, h_first
        if rng.random() < 0.5:
            k_first, k_second = k_second, k_first
        ua, ub, uc, ud = gadget.spots
        assignments[ua] = (h_first,)
        assignments[ub] = (h_second,)
        assignments[uc] = (k_first,)
        assignments[ud] = (k_second,)
        side_h_edges = (canonical_edge(gadget.a, ua), canonical_edge(gadget.b, ub))
        side_k_edges = (canonical_edge(gadget.c, uc), canonical_edge(gadget.d, ud))
        grouping = (canonical_edge(gadget.a, gadget.b), canonical_edge(gadget.c, gadget.d))
        hub_edges: tuple[Edge, ...] = ()
        nonhub_edges: tuple[Edge, ...] = ()
        motif_edges = tuple(
            sorted(set(routing) | set(side_h_edges) | set(side_k_edges) | set(grouping))
        )
        class_path = tuple(
            sorted(
                {
                    canonical_edge(gadget.target, gadget.a),
                    canonical_edge(gadget.a, ua),
                    canonical_edge(gadget.target, gadget.b),
                    canonical_edge(gadget.b, ub),
                }
            )
        )
        informative = (gadget.target, *gadget.branches, *gadget.spots)
        roles = tuple(
            [(gadget.target, "target")]
            + [(branch, "branch") for branch in gadget.branches]
            + [(spot, "second_hop") for spot in gadget.spots]
        )
        return (
            tuple(sorted(assignments.items())),
            motif_edges,
            routing,
            side_h_edges,
            side_k_edges,
            grouping,
            hub_edges,
            nonhub_edges,
            class_path,
            side_k_edges,
            informative,
            roles,
        )

    hub_pair = B_HUB_PAIRS[domain]
    nonhub_pairs = list(B_NONHUB_PAIRS[domain])
    rng.shuffle(nonhub_pairs)
    hub, c_spot, d_spot = int(gadget.hub), int(gadget.c_spot), int(gadget.d_spot)
    assignments[hub] = tuple(sorted(hub_pair))
    assignments[c_spot] = tuple(sorted(nonhub_pairs[0]))
    assignments[d_spot] = tuple(sorted(nonhub_pairs[1]))
    hub_edges = (canonical_edge(gadget.a, hub), canonical_edge(gadget.b, hub))
    nonhub_edges = (
        canonical_edge(gadget.c, c_spot),
        canonical_edge(gadget.d, d_spot),
    )
    side_h_edges = hub_edges
    side_k_edges = nonhub_edges
    grouping: tuple[Edge, ...] = ()
    motif_edges = tuple(sorted(set(routing) | set(hub_edges) | set(nonhub_edges)))
    class_path = tuple(
        sorted(
            {
                canonical_edge(gadget.target, gadget.a),
                canonical_edge(gadget.a, hub),
                canonical_edge(gadget.target, gadget.c),
                canonical_edge(gadget.c, c_spot),
                canonical_edge(gadget.target, gadget.d),
                canonical_edge(gadget.d, d_spot),
            }
        )
    )
    informative = (gadget.target, *gadget.branches, *gadget.spots)
    roles = tuple(
        [(gadget.target, "target")]
        + [(branch, "branch") for branch in gadget.branches]
        + [(spot, "second_hop") for spot in gadget.spots]
    )
    return (
        tuple(sorted(assignments.items())),
        motif_edges,
        routing,
        side_h_edges,
        side_k_edges,
        grouping,
        hub_edges,
        nonhub_edges,
        class_path,
        nonhub_edges,
        informative,
        roles,
    )


def _count_matrix(
    num_nodes: int,
    program_assignments: dict[int, tuple[str, ...]],
    config: SpatialNicheV4SimulationConfig,
    rng: np.random.Generator,
    feature_groups: dict[str, tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def generate_v4_section(
    config: SpatialNicheV4SimulationConfig, section_index: int
) -> SpatialNicheV4Section:
    if not 0 <= section_index < config.num_sections:
        raise ValueError("section_index is outside simulation_v4.num_sections")
    child = np.random.SeedSequence([int(config.seed), int(section_index)])
    geometry_seed, expression_seed = child.spawn(2)
    section_seed = int(child.generate_state(1, dtype=np.uint32)[0])
    geometry_rng = np.random.default_rng(geometry_seed)
    expression_rng = np.random.default_rng(expression_seed)
    coords, edges = _hex_spot_graph(config.n_side, config.spot_pitch_um)
    neighbors = _adjacency(int(coords.shape[0]), edges)
    distances = _all_distances(neighbors)
    distributed, convergent = enumerate_gadgets(coords, edges)
    if not distributed or not convergent:
        raise PackingError("no valid v4 gadgets in the lattice")
    selected_a, selected_b, attempts = _select_gadgets(
        distributed, convergent, config, geometry_rng, distances
    )
    selected: list[tuple[V4Gadget, int]] = []
    for gadgets in (selected_a, selected_b):
        labels = [
            domain
            for domain in range(config.num_domains)
            for _ in range(config.targets_per_scenario)
        ]
        geometry_rng.shuffle(labels)
        for gadget, label in zip(gadgets, labels, strict=True):
            selected.append((gadget, int(label)))
    selected.sort(key=lambda item: item[0].target)

    assignments_by_target: list[dict[int, tuple[str, ...]]] = []
    targets: list[V4TargetRecord] = []
    claimed: dict[int, tuple[str, ...]] = {}
    for gadget, domain in selected:
        result = _assign_programs(gadget, domain, expression_rng)
        (
            assignments,
            motif_edges,
            routing,
            side_h_edges,
            side_k_edges,
            grouping,
            hub_edges,
            nonhub_edges,
            class_path,
            alternative,
            informative,
            roles,
        ) = result
        assignment_dict = dict(assignments)
        for node, programs in assignment_dict.items():
            if node in claimed:
                raise PackingError(f"program assignment conflict at spot {node}")
            claimed[node] = programs
        targets.append(
            V4TargetRecord(
                node_id=gadget.target,
                domain=domain,
                archetype=gadget.archetype,
                branches=gadget.branches,
                spots=gadget.spots,
                hub=gadget.hub,
                c_spot=gadget.c_spot,
                d_spot=gadget.d_spot,
                motif_edges=motif_edges,
                routing_edges=routing,
                side_h_edges=side_h_edges,
                side_k_edges=side_k_edges,
                grouping_edges=grouping,
                hub_edges=hub_edges,
                nonhub_edges=nonhub_edges,
                class_path_edges=class_path,
                alternative_edges=alternative,
                informative_nodes=informative,
                node_roles=roles,
                program_assignments=assignments,
            )
        )
        assignments_by_target.append(assignment_dict)

    domains = np.full(int(coords.shape[0]), -1, dtype=np.int64)
    for target in targets:
        domains[target.node_id] = target.domain
    gene_names, feature_groups = gene_features_v4(config)
    counts, expression, library_sizes = _count_matrix(
        int(coords.shape[0]), claimed, config, expression_rng, feature_groups
    )
    return SpatialNicheV4Section(
        section_id=f"section_{section_index:03d}",
        section_seed=section_seed,
        coords=coords,
        domains=domains,
        counts=counts,
        expression=expression,
        gene_names=gene_names,
        feature_groups=feature_groups,
        edges=tuple(sorted((int(u), int(v)) for u, v in edges)),
        neighbors=neighbors,
        targets=tuple(targets),
        library_sizes=library_sizes,
        observed_library_sizes=counts.sum(axis=1).astype(np.int64),
        config=config,
        packing_attempts_used=attempts,
    )


def generate_v4_sections(
    config: SpatialNicheV4SimulationConfig,
) -> tuple[SpatialNicheV4Section, ...]:
    return tuple(generate_v4_section(config, index) for index in range(config.num_sections))
