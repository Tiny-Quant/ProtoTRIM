"""Fixed-lattice, relation-identifiable clean variant of spatial v4.

The section graph is generated once by the existing hexagonal lattice helper.
Class labels change molecular assignments only; no physical edge is ever
inserted, removed, or rewired.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import combinations
from typing import Any

import numpy as np

from .config import SpatialNicheV4SimulationConfig
from .simulation import _adjacency
from .simulation_v4 import (
    _all_distances,
    _count_matrix,
    canonical_edge,
    gene_features_v4,
)
from .simulation_visium import _hex_spot_graph

Edge = tuple[int, int]
ARCHETYPES = ("distributed", "convergent")
PROGRAMS = ("A", "B", "C", "D", "P", "Q", "R", "S")
PREDICTIVE_PROGRAMS = ("P", "Q", "R", "S")
CONTEXT_PROGRAMS = ("A", "B", "C", "D")
CLASS_MATCHINGS: tuple[tuple[tuple[str, str], tuple[str, str]], ...] = (
    (("P", "Q"), ("R", "S")),
    (("P", "R"), ("Q", "S")),
    (("P", "S"), ("Q", "R")),
)


@dataclass(frozen=True)
class CleanTemplate:
    """One rooted physical layout; all listed edges already exist in the lattice."""

    archetype: str
    target: int
    program_sites: tuple[int, int, int, int]
    context_sites: tuple[int, int, int, int]
    program_edges: tuple[Edge, ...]
    hub: int | None = None
    active_sites: tuple[int, int] | None = None

    @property
    def claimed_sites(self) -> tuple[int, ...]:
        return (*self.program_sites, *self.context_sites)


@dataclass(frozen=True)
class CleanTargetRecord:
    node_id: int
    domain: int
    archetype: str
    program_assignments: tuple[tuple[int, tuple[str, ...]], ...]
    context_sites: tuple[int, ...]
    program_sites: tuple[int, ...]
    active_pairs: tuple[tuple[str, str], ...]
    active_pair: tuple[str, str] | None
    hub: int | None
    core_edges: tuple[Edge, ...]
    root_connector_edges: tuple[Edge, ...]
    witnesses: tuple[tuple[Edge, ...], ...]
    ambiguous_edges: tuple[Edge, ...]

    def as_json(self) -> dict[str, Any]:
        return {
            "node_id": int(self.node_id),
            "domain": int(self.domain),
            "archetype": self.archetype,
            "program_assignments": [
                [int(node), list(programs)]
                for node, programs in self.program_assignments
            ],
            "context_sites": [int(node) for node in self.context_sites],
            "program_sites": [int(node) for node in self.program_sites],
            "active_pairs": [list(pair) for pair in self.active_pairs],
            "active_pair": None if self.active_pair is None else list(self.active_pair),
            "hub": None if self.hub is None else int(self.hub),
            "core_edges": [list(edge) for edge in self.core_edges],
            "root_connector_edges": [list(edge) for edge in self.root_connector_edges],
            "witnesses": [[list(edge) for edge in witness] for witness in self.witnesses],
            "ambiguous_edges": [list(edge) for edge in self.ambiguous_edges],
        }


@dataclass(frozen=True)
class SpatialNicheV4CleanSection:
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
    targets: tuple[CleanTargetRecord, ...]
    library_sizes: np.ndarray
    observed_library_sizes: np.ndarray
    config: SpatialNicheV4SimulationConfig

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
        undirected = np.asarray(self.edges, dtype=np.int64)
        return np.concatenate((undirected.T, undirected[:, ::-1].T), axis=1)

    def target_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for target in self.targets:
            key = f"domain_{target.domain}:{target.archetype}"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def data_hash(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.section_id.encode())
        for array, dtype in (
            (self.coords, np.float64),
            (self.domains, np.int64),
            (self.counts, np.int32),
            (self.expression, np.float32),
            (self.library_sizes, np.int64),
        ):
            digest.update(np.ascontiguousarray(array, dtype=dtype).tobytes())
        digest.update(json.dumps(self.gene_names).encode())
        digest.update(json.dumps(asdict(self.config), sort_keys=True).encode())
        digest.update(json.dumps([list(edge) for edge in self.edges]).encode())
        digest.update(
            json.dumps([record.as_json() for record in self.targets], sort_keys=True).encode()
        )
        return digest.hexdigest()[:16]

    def metadata(self) -> dict[str, Any]:
        return {
            "generator": "spatial_niche_v4_clean",
            "section_id": self.section_id,
            "section_seed": int(self.section_seed),
            "num_nodes": self.num_nodes,
            "num_edges": len(self.edges),
            "num_genes": self.num_genes,
            "num_targets": len(self.targets),
            "target_counts": self.target_counts(),
            "data_hash": self.data_hash(),
            "expression_summary": {
                "mean": float(self.expression.mean()),
                "sd": float(self.expression.std()),
                "finite": bool(np.isfinite(self.expression).all()),
            },
            "library_size_summary": {
                "expected_mean": float(self.library_sizes.mean()),
                "observed_mean": float(self.observed_library_sizes.mean()),
                "observed_median": float(np.median(self.observed_library_sizes)),
            },
        }


def _edge_set(edges: Sequence[Edge]) -> set[Edge]:
    return {canonical_edge(int(u), int(v)) for u, v in edges}


def _root_hops(
    target: int, neighbors: Sequence[Sequence[int]]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    first = tuple(sorted(int(node) for node in neighbors[target]))
    first_set = set(first)
    second = {
        int(other)
        for node in first
        for other in neighbors[node]
        if int(other) != target and int(other) not in first_set
    }
    return first, tuple(sorted(second))


def _common_first_hop(
    left: int,
    right: int,
    first_hop: Sequence[int],
    neighbors: Sequence[Sequence[int]],
) -> set[int]:
    left_neighbors = set(int(node) for node in neighbors[left])
    right_neighbors = set(int(node) for node in neighbors[right])
    return left_neighbors & right_neighbors & set(int(node) for node in first_hop)


def _distributed_template(
    target: int,
    first_hop: tuple[int, ...],
    second_hop: tuple[int, ...],
    neighbors: Sequence[Sequence[int]],
) -> CleanTemplate | None:
    """Find four first-hop sites inducing exactly two disjoint physical edges."""
    for sites in combinations(first_hop, 4):
        site_edges = tuple(
            canonical_edge(left, right)
            for left, right in combinations(sites, 2)
            if right in neighbors[left]
        )
        if len(site_edges) != 2 or set(site_edges[0]) & set(site_edges[1]):
            continue
        context = tuple(node for node in second_hop[:4])
        if len(context) != 4 or set(context) & set(sites):
            continue
        return CleanTemplate(
            archetype="distributed",
            target=int(target),
            program_sites=tuple(int(node) for node in sites),
            context_sites=tuple(int(node) for node in context),
            program_edges=tuple(sorted(site_edges)),
        )
    return None


def _convergent_template(
    target: int,
    first_hop: tuple[int, ...],
    second_hop: tuple[int, ...],
    neighbors: Sequence[Sequence[int]],
) -> CleanTemplate | None:
    """Find one unique root-visible shared hub and noncompeting P/Q/R/S sites."""
    for hub in first_hop:
        hub_program_sites = [node for node in second_hop if node in neighbors[hub]]
        for active in combinations(hub_program_sites, 2):
            left, right = (int(node) for node in active)
            if right in neighbors[left]:
                continue
            if _common_first_hop(left, right, first_hop, neighbors) != {int(hub)}:
                continue
            remaining_sites = [node for node in second_hop if node not in (left, right)]
            for inactive in combinations(remaining_sites, 2):
                sites = (left, right, int(inactive[0]), int(inactive[1]))
                competing = False
                for a, b in combinations(sites, 2):
                    if {a, b} == {left, right}:
                        continue
                    if b in neighbors[a] or _common_first_hop(a, b, first_hop, neighbors):
                        competing = True
                        break
                if competing:
                    continue
                context = tuple(
                    node for node in second_hop if node not in sites
                )[:4]
                if len(context) != 4:
                    continue
                return CleanTemplate(
                    archetype="convergent",
                    target=int(target),
                    program_sites=tuple(sites),
                    context_sites=tuple(int(node) for node in context),
                    program_edges=tuple(
                        sorted((canonical_edge(left, int(hub)), canonical_edge(right, int(hub))))
                    ),
                    hub=int(hub),
                    active_sites=(left, right),
                )
    return None


def enumerate_clean_templates(
    coords: np.ndarray, edges: Sequence[Edge]
) -> tuple[dict[int, CleanTemplate], dict[int, CleanTemplate]]:
    """Return one valid local template per root and archetype, where available."""
    neighbors = _adjacency(int(coords.shape[0]), edges)
    distributed: dict[int, CleanTemplate] = {}
    convergent: dict[int, CleanTemplate] = {}
    for target in range(len(neighbors)):
        first, second = _root_hops(target, neighbors)
        # Exclude boundaries so every example has the same complete hex ego geometry.
        if len(first) != 6 or len(second) != 12:
            continue
        d_template = _distributed_template(target, first, second, neighbors)
        c_template = _convergent_template(target, first, second, neighbors)
        if d_template is not None:
            distributed[target] = d_template
        if c_template is not None:
            convergent[target] = c_template
    return distributed, convergent


@lru_cache(maxsize=8)
def _cached_lattice_geometry(
    n_side: int, spot_pitch_um: float
) -> tuple[
    np.ndarray,
    tuple[Edge, ...],
    tuple[tuple[int, ...], ...],
    dict[int, CleanTemplate],
    dict[int, CleanTemplate],
    np.ndarray,
]:
    """Cache only class-independent lattice geometry across section generation."""
    coords, raw_edges = _hex_spot_graph(int(n_side), float(spot_pitch_um))
    edges = tuple(sorted((int(u), int(v)) for u, v in raw_edges))
    neighbor_rows = _adjacency(int(coords.shape[0]), edges)
    distributed, convergent = enumerate_clean_templates(coords, edges)
    distances = _all_distances(neighbor_rows)
    return (
        coords,
        edges,
        tuple(tuple(int(v) for v in row) for row in neighbor_rows),
        distributed,
        convergent,
        distances,
    )


def _pack_roots(
    candidates: Sequence[int],
    distances: np.ndarray,
    *,
    count: int,
    min_distance: int,
    attempts: int,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    if count > len(candidates):
        raise RuntimeError(f"need {count} shared roots, only {len(candidates)} are available")
    for _ in range(attempts):
        order = rng.permutation(len(candidates))
        chosen: list[int] = []
        for ordinal in order:
            root = int(candidates[int(ordinal)])
            if all(int(distances[root, prior]) >= min_distance for prior in chosen):
                chosen.append(root)
                if len(chosen) == count:
                    return tuple(chosen)
    raise RuntimeError(
        f"could not pack {count} clean target roots at distance >= {min_distance} "
        f"after {attempts} deterministic attempts"
    )


def _assign_target(
    template: CleanTemplate,
    domain: int,
    rng: np.random.Generator,
) -> CleanTargetRecord:
    matching = CLASS_MATCHINGS[int(domain)]
    assignments: dict[int, tuple[str, ...]] = {}
    root = int(template.target)

    if template.archetype == "distributed":
        edge_pairs = list(template.program_edges)
        rng.shuffle(edge_pairs)
        active_pairs = tuple(tuple(pair) for pair in matching)
        for edge, pair in zip(edge_pairs, matching, strict=True):
            ordered_pair = list(pair)
            rng.shuffle(ordered_pair)
            assignments[int(edge[0])] = (ordered_pair[0],)
            assignments[int(edge[1])] = (ordered_pair[1],)
        core_edges = tuple(sorted(template.program_edges))
        connectors = tuple(
            canonical_edge(root, node) for node in template.program_sites
        )
        witnesses = tuple(
            tuple(sorted((core, canonical_edge(root, endpoint))))
            for core in core_edges
            for endpoint in core
        )
        active_pair = None
        hub = None
    else:
        active_index = int(rng.integers(0, 2))
        active_pair = tuple(matching[active_index])
        inactive_pair = tuple(matching[1 - active_index])
        active_sites = tuple(template.active_sites or template.program_sites[:2])
        inactive_sites = tuple(
            node for node in template.program_sites if node not in active_sites
        )
        active_values = list(active_pair)
        inactive_values = list(inactive_pair)
        rng.shuffle(active_values)
        rng.shuffle(inactive_values)
        for node, program in zip(active_sites, active_values, strict=True):
            assignments[int(node)] = (program,)
        for node, program in zip(inactive_sites, inactive_values, strict=True):
            assignments[int(node)] = (program,)
        core_edges = tuple(sorted(template.program_edges))
        hub = int(template.hub)
        connectors = (canonical_edge(root, hub),)
        witnesses = (tuple(sorted((*core_edges, connectors[0]))),)
        active_pairs = (active_pair,)

    context_programs = list(CONTEXT_PROGRAMS)
    rng.shuffle(context_programs)
    for node, program in zip(template.context_sites, context_programs, strict=True):
        assignments[int(node)] = (program,)

    return CleanTargetRecord(
        node_id=root,
        domain=int(domain),
        archetype=template.archetype,
        program_assignments=tuple(sorted(assignments.items())),
        context_sites=template.context_sites,
        program_sites=template.program_sites,
        active_pairs=tuple(tuple(pair) for pair in active_pairs),
        active_pair=active_pair,
        hub=hub,
        core_edges=core_edges,
        root_connector_edges=tuple(sorted(connectors)),
        witnesses=witnesses,
        ambiguous_edges=(),
    )


def _annotate_ambiguous_second_hop_relations(
    target: CleanTargetRecord,
    neighbors: Sequence[Sequence[int]],
) -> CleanTargetRecord:
    """Mark program-pair links through out-of-receptive-field second-hop hubs."""
    first, second = _root_hops(target.node_id, neighbors)
    del first
    assignments = dict(target.program_assignments)
    predictive_nodes = sorted(
        node
        for node, programs in assignments.items()
        if any(program in PREDICTIVE_PROGRAMS for program in programs)
    )
    candidates: set[Edge] = set()
    for left, right in combinations(predictive_nodes, 2):
        common = set(neighbors[left]) & set(neighbors[right]) & set(second)
        for hub in common:
            candidates.add(canonical_edge(left, int(hub)))
            candidates.add(canonical_edge(right, int(hub)))
    potential = {edge for witness in target.witnesses for edge in witness}
    ambiguous = candidates - set(target.core_edges) - potential
    return replace(target, ambiguous_edges=tuple(sorted(ambiguous)))


def counterfactual_program_assignments(
    record: CleanTargetRecord, new_domain: int, rng: np.random.Generator
) -> dict[int, tuple[str, ...]]:
    """Reassign programs on the same sites to a new class; never edits edges."""
    if int(new_domain) not in range(3):
        raise ValueError("new_domain must be one of 0, 1, 2")
    if record.archetype == "distributed":
        template = CleanTemplate(
            archetype="distributed",
            target=record.node_id,
            program_sites=tuple(record.program_sites),
            context_sites=tuple(record.context_sites),
            program_edges=tuple(record.core_edges),
        )
        changed = _assign_target(template, int(new_domain), rng)
        return dict(changed.program_assignments)

    template = CleanTemplate(
        archetype="convergent",
        target=record.node_id,
        program_sites=tuple(record.program_sites),
        context_sites=tuple(record.context_sites),
        program_edges=tuple(record.core_edges),
        hub=record.hub,
        active_sites=tuple(
            node for node in record.program_sites
            if canonical_edge(node, int(record.hub)) in record.core_edges
        ),
    )
    changed = _assign_target(template, int(new_domain), rng)
    return dict(changed.program_assignments)


def relation_disrupted_program_assignments(
    record: CleanTargetRecord,
    neighbors: Sequence[Sequence[int]],
    rng: np.random.Generator,
) -> dict[int, tuple[str, ...]]:
    """Move P/Q/R/S to noncompeting second-hop sites without editing edges.

    Context programs move to the original predictive-program sites, preserving
    the one-each molecular composition while deliberately leaving the ordinary
    labeled data distribution. No class label is assigned to this intervention.
    """
    first, second = _root_hops(record.node_id, neighbors)
    predictive_nodes = set(record.program_sites)
    available = [node for node in second if node not in predictive_nodes]
    for safe_sites in combinations(available, 4):
        valid = True
        for left, right in combinations(safe_sites, 2):
            if right in neighbors[left] or _common_first_hop(left, right, first, neighbors):
                valid = False
                break
        if valid:
            break
    else:
        raise RuntimeError(
            f"no relation-disruption placement exists for target {record.node_id}"
        )

    assignments = dict(record.program_assignments)
    predictive = [
        program
        for node in record.program_sites
        for program in assignments.pop(int(node), ())
        if program in PREDICTIVE_PROGRAMS
    ]
    context = [
        program
        for node in record.context_sites
        for program in assignments.pop(int(node), ())
        if program in CONTEXT_PROGRAMS
    ]
    if len(predictive) != 4 or len(context) != 4:
        raise RuntimeError(
            "relation-disruption intervention requires four genes per program family"
        )
    rng.shuffle(predictive)
    rng.shuffle(context)
    for node, program in zip(safe_sites, predictive, strict=True):
        assignments[int(node)] = (program,)
    for node, program in zip(record.program_sites, context, strict=True):
        assignments[int(node)] = (program,)
    return assignments


def generate_clean_section(
    config: SpatialNicheV4SimulationConfig, section_index: int
) -> SpatialNicheV4CleanSection:
    if not 0 <= int(section_index) < config.num_sections:
        raise ValueError("section_index is outside simulation_v4.num_sections")
    if int(config.min_target_distance) < 5:
        raise ValueError(
            "spatial_niche_v4_clean requires min_target_distance >= 5 so two-hop "
            "program assignments cannot overlap"
        )
    seed_sequence = np.random.SeedSequence([int(config.seed), int(section_index)])
    geometry_seed, assignment_seed, expression_seed = seed_sequence.spawn(3)
    geometry_rng = np.random.default_rng(geometry_seed)
    assignment_rng = np.random.default_rng(assignment_seed)
    expression_rng = np.random.default_rng(expression_seed)

    (
        coords,
        edges,
        neighbors,
        distributed,
        convergent,
        distances,
    ) = _cached_lattice_geometry(int(config.n_side), float(config.spot_pitch_um))
    common_roots = tuple(sorted(set(distributed) & set(convergent)))
    if not common_roots:
        raise RuntimeError("no roots support both clean archetypes on the fixed lattice")

    targets_per_archetype = int(config.num_domains) * int(config.targets_per_scenario)
    target_count = 2 * targets_per_archetype
    roots = _pack_roots(
        common_roots,
        distances,
        count=target_count,
        min_distance=int(config.min_target_distance),
        attempts=int(config.packing_attempts),
        rng=geometry_rng,
    )
    archetypes = ["distributed"] * targets_per_archetype + [
        "convergent"
    ] * targets_per_archetype
    geometry_rng.shuffle(archetypes)
    domains_by_arch = {
        archetype: [
            domain
            for domain in range(int(config.num_domains))
            for _ in range(int(config.targets_per_scenario))
        ]
        for archetype in ARCHETYPES
    }
    for labels in domains_by_arch.values():
        assignment_rng.shuffle(labels)

    targets: list[CleanTargetRecord] = []
    claimed: dict[int, tuple[str, ...]] = {}
    for root, archetype in zip(roots, archetypes, strict=True):
        label = domains_by_arch[archetype].pop()
        template = distributed[root] if archetype == "distributed" else convergent[root]
        target = _annotate_ambiguous_second_hop_relations(
            _assign_target(template, label, assignment_rng), neighbors
        )
        for node, programs in target.program_assignments:
            if node in claimed:
                raise RuntimeError(f"program assignment conflict at physical spot {node}")
            claimed[node] = programs
        targets.append(target)
    targets.sort(key=lambda target: target.node_id)
    if any(domains_by_arch.values()):
        raise RuntimeError("not all balanced class/archetype assignments were consumed")

    domains = np.full(int(coords.shape[0]), -1, dtype=np.int64)
    for target in targets:
        domains[target.node_id] = target.domain

    gene_names, feature_groups = gene_features_v4(config)
    counts, expression, library_sizes = _count_matrix(
        int(coords.shape[0]), claimed, config, expression_rng, feature_groups
    )
    return SpatialNicheV4CleanSection(
        section_id=f"section_{section_index:03d}",
        section_seed=int(seed_sequence.generate_state(1, dtype=np.uint32)[0]),
        coords=coords,
        domains=domains,
        counts=counts,
        expression=expression,
        gene_names=gene_names,
        feature_groups=feature_groups,
        edges=edges,
        neighbors=neighbors,
        targets=tuple(targets),
        library_sizes=library_sizes,
        observed_library_sizes=counts.sum(axis=1).astype(np.int64),
        config=config,
    )


def generate_clean_sections(
    config: SpatialNicheV4SimulationConfig,
) -> tuple[SpatialNicheV4CleanSection, ...]:
    return tuple(generate_clean_section(config, index) for index in range(config.num_sections))
