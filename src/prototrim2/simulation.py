"""Controlled spatial niche simulation (v0) for node classification.

Scientific purpose
------------------
Create a *small* node-classification problem in which the label is a spatial
domain, the target's own expression is deliberately too weak to classify it,
and each domain contains several latent local niche configurations.  The model
never sees the niche; it is simulation metadata used afterwards to ask whether
multiple same-class prototypes spontaneously specialize.

Representation
--------------
The model sees only ``G = (V, E, X)``: spatial points, an undirected symmetric
kNN graph, and node gene-expression vectors.  There are no ligand/receptor
objects and no directed edge types.  A small block of clean synthetic genes
(``L_A, R_A, L_B, R_B``) nevertheless lets the *simulator* define directional
interaction states

    u ->_A v   iff   L_A is high in u and R_A is high in v,

so two neighbourhoods with identical topology and identical target expression
can realize different directional configurations.

Label
-----
``Y_t`` is the spatial domain of the target, never the niche and never the
interaction orientation.

Niche subtypes
--------------
Assigned by a rule applied to the *rooted ego graph* within ``NICHE_HOPS``
hops, not to the 2-D drawing:

``interior``   nothing foreign within 2 hops
``island``     all 1-hop neighbours share the domain, but a sizeable fraction
               of the 2-hop ring is foreign
``interface``  foreign nodes present in the 1-hop ring and locally coherent
``mixed``      foreign nodes present in the 1-hop ring and interspersed
``ambiguous``  none of the above; kept as context, never used as a target

Ground truth
------------
Three kinds, recorded separately:

1. the domain class ``Y_t``;
2. the latent niche subtype (post-hoc specialization analysis only);
3. the *structural witness*: the target-connected, subtype-specific edge set
   that instantiates the niche.

The witness is never a plain star.  It is a union of canonical shortest paths
rooted at the target, so that every witness edge lies on a path from the target
through other witness edges, and it carries exactly the evidence that defines
the subtype.  In particular the ``interior`` witness includes the two-hop
evidence, because two-hop homogeneity is what defines ``interior``.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import SpatialNicheSimulationConfig

#: Radius, in hops, of the local configuration that defines a niche subtype.
NICHE_HOPS = 2

NICHE_SUBTYPES = ("interior", "island", "interface", "mixed")
AMBIGUOUS = "ambiguous"
ORIENTATIONS = ("none", "relay", "hub")

#: The four clean synthetic sender/receiver genes.
LR_GENE_NAMES = ("L_A", "R_A", "L_B", "R_B")

Edge = tuple[int, int]


def _canonical(u: int, v: int) -> Edge:
    return (u, v) if u < v else (v, u)


@dataclass(frozen=True)
class TargetRecord:
    """One labelled target node and its recorded ground truth."""

    node_id: int
    domain: int
    niche: str
    orientation: str
    witness_edges: tuple[Edge, ...]
    witness_nodes: tuple[int, ...]
    interaction_edges: tuple[Edge, ...]

    def as_json(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "domain": self.domain,
            "niche": self.niche,
            "orientation": self.orientation,
            "witness_edges": [list(edge) for edge in self.witness_edges],
            "witness_nodes": list(self.witness_nodes),
            "interaction_edges": [list(edge) for edge in self.interaction_edges],
        }


@dataclass(frozen=True)
class SpatialNicheSection:
    """One deterministic tissue section plus its labelled targets."""

    coords: np.ndarray                      # [n, 2] float64
    domains: np.ndarray                     # [n] int64
    expression: np.ndarray                  # [n, num_genes] float32
    gene_names: tuple[str, ...]
    edges: tuple[Edge, ...]                 # unique undirected, sorted
    neighbors: tuple[tuple[int, ...], ...]
    niches: tuple[str, ...]                 # per node, including 'ambiguous'
    targets: tuple[TargetRecord, ...]
    config: SpatialNicheSimulationConfig

    @property
    def num_nodes(self) -> int:
        return int(self.coords.shape[0])

    @property
    def num_genes(self) -> int:
        return len(self.gene_names)

    def arc_index(self) -> np.ndarray:
        """Directed arcs ``[2, 2|E|]`` with both orientations of every edge."""
        if not self.edges:
            return np.zeros((2, 0), dtype=np.int64)
        array = np.asarray(self.edges, dtype=np.int64)
        return np.concatenate([array.T, array[:, ::-1].T], axis=1)

    def target_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.targets:
            key = f"domain_{record.domain}:{record.niche}"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def orientation_counts(self) -> dict[str, int]:
        counts = {name: 0 for name in ORIENTATIONS}
        for record in self.targets:
            counts[record.orientation] += 1
        return counts

    def orientation_rate_by_domain(self) -> dict[str, float]:
        """Residual dependence of "is oriented" on the label, for auditing.

        Counts are equalized per (domain, niche) cell, so any spread here is
        purely an artefact of unequal cell sizes.
        """
        totals: dict[int, int] = {}
        oriented: dict[int, int] = {}
        for record in self.targets:
            totals[record.domain] = totals.get(record.domain, 0) + 1
            oriented[record.domain] = oriented.get(record.domain, 0) + int(
                record.orientation != "none"
            )
        return {
            f"domain_{domain}": oriented[domain] / totals[domain]
            for domain in sorted(totals)
        }

    def orientation_cells(self) -> dict[str, dict[str, int]]:
        """Per (domain, niche) cell: total, oriented, relay and hub counts."""
        cells: dict[str, dict[str, int]] = {}
        for record in self.targets:
            key = f"domain_{record.domain}:{record.niche}"
            cell = cells.setdefault(
                key, {"total": 0, "oriented": 0, "relay": 0, "hub": 0}
            )
            cell["total"] += 1
            if record.orientation != "none":
                cell["oriented"] += 1
                cell[record.orientation] += 1
        return dict(sorted(cells.items()))

    def data_hash(self) -> str:
        """Content hash over everything the model or its ground truth sees."""
        hasher = hashlib.sha256()
        hasher.update(np.ascontiguousarray(self.coords, dtype=np.float64).tobytes())
        hasher.update(np.ascontiguousarray(self.domains, dtype=np.int64).tobytes())
        hasher.update(np.ascontiguousarray(self.expression, dtype=np.float32).tobytes())
        hasher.update(json.dumps([list(edge) for edge in self.edges]).encode("utf-8"))
        hasher.update(
            json.dumps(
                [record.as_json() for record in self.targets], sort_keys=True
            ).encode("utf-8")
        )
        return hasher.hexdigest()[:16]

    def metadata(self) -> dict[str, Any]:
        return {
            "generator": "spatial_niche_v0",
            "niche_hops": NICHE_HOPS,
            "num_nodes": self.num_nodes,
            "num_edges": len(self.edges),
            "num_genes": self.num_genes,
            "gene_names": list(self.gene_names),
            "num_domains": int(self.config.num_domains),
            "num_targets": len(self.targets),
            "target_counts": self.target_counts(),
            "orientation_counts": self.orientation_counts(),
            "orientation_rate": (
                1.0 - self.orientation_counts()["none"] / len(self.targets)
                if self.targets else 0.0
            ),
            "orientation_rate_by_domain": self.orientation_rate_by_domain(),
            "orientation_cells": self.orientation_cells(),
            "data_hash": self.data_hash(),
        }


# ---------------------------------------------------------------------------
# Layout and graph
# ---------------------------------------------------------------------------


def _jittered_lattice(
    config: SpatialNicheSimulationConfig, rng: np.random.Generator
) -> np.ndarray:
    spacing = 1.0 / config.n_side
    grid = (np.arange(config.n_side) + 0.5) * spacing
    xs, ys = np.meshgrid(grid, grid, indexing="ij")
    base = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1)
    offsets = rng.uniform(-config.jitter, config.jitter, size=base.shape) * spacing
    return np.clip(base + offsets, 0.0, 1.0)


def _symmetric_knn_edges(coords: np.ndarray, k: int) -> tuple[Edge, ...]:
    """Symmetric kNN edge set: ``{u,v}`` is an edge if either is a kNN of the other."""
    from scipy.spatial import cKDTree

    tree = cKDTree(coords)
    _, indices = tree.query(coords, k=min(k + 1, coords.shape[0]))
    pairs: set[Edge] = set()
    for u, row in enumerate(indices):
        for v in row[1:]:
            if int(v) != u:
                pairs.add(_canonical(u, int(v)))
    return tuple(sorted(pairs))


def _adjacency(num_nodes: int, edges: tuple[Edge, ...]) -> tuple[tuple[int, ...], ...]:
    buckets: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        buckets[u].append(v)
        buckets[v].append(u)
    return tuple(tuple(sorted(bucket)) for bucket in buckets)


# ---------------------------------------------------------------------------
# Domains
# ---------------------------------------------------------------------------


def _band_domains(coords: np.ndarray, num_domains: int) -> np.ndarray:
    bands = np.floor(coords[:, 1] * num_domains).astype(np.int64)
    return np.clip(bands, 0, num_domains - 1)


def _disk_centers(
    count: int,
    rng: np.random.Generator,
    *,
    y_values: np.ndarray,
    min_separation: float,
    taken: list[np.ndarray],
) -> list[np.ndarray]:
    """Rejection-sample disk centres that stay apart from already-placed disks."""
    centers: list[np.ndarray] = []
    attempts = 0
    while len(centers) < count and attempts < 400 * max(count, 1):
        attempts += 1
        y = float(y_values[rng.integers(len(y_values))])
        candidate = np.asarray([float(rng.uniform(0.08, 0.92)), y])
        if all(
            float(np.linalg.norm(candidate - other)) >= min_separation
            for other in taken + centers
        ):
            centers.append(candidate)
    return centers


def _plant_structures(
    coords: np.ndarray,
    domains: np.ndarray,
    config: SpatialNicheSimulationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Overlay mixed interface patches and foreign islands on the base bands."""
    spacing = 1.0 / config.n_side
    planted = domains.copy()
    interfaces = np.asarray(
        [index / config.num_domains for index in range(1, config.num_domains)]
    )
    interior_rows = np.asarray(
        [(index + 0.5) / config.num_domains for index in range(config.num_domains)]
    )

    mixed_radius = config.mixed_patch_radius_scale * spacing
    island_radius = config.island_radius_scale * spacing
    separation = 2.5 * max(mixed_radius, island_radius)

    placed: list[np.ndarray] = []
    mixed_centers = _disk_centers(
        config.mixed_patches, rng,
        y_values=interfaces, min_separation=separation, taken=placed,
    )
    placed.extend(mixed_centers)
    island_centers = _disk_centers(
        config.islands, rng,
        y_values=interior_rows, min_separation=separation, taken=placed,
    )

    for center in mixed_centers:
        inside = np.flatnonzero(np.linalg.norm(coords - center, axis=1) <= mixed_radius)
        if inside.size == 0:
            continue
        band = int(np.floor(center[1] * config.num_domains))
        lower = max(band - 1, 0)
        upper = min(band, config.num_domains - 1)
        if lower == upper:
            continue
        planted[inside] = rng.choice([lower, upper], size=inside.size)

    for center in island_centers:
        inside = np.flatnonzero(np.linalg.norm(coords - center, axis=1) <= island_radius)
        if inside.size == 0:
            continue
        host = int(planted[inside[0]])
        foreign = (host + 1) % config.num_domains
        planted[inside] = foreign

    return planted


# ---------------------------------------------------------------------------
# Niche classification
# ---------------------------------------------------------------------------


def _rings(
    node: int, neighbors: tuple[tuple[int, ...], ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    ring1 = neighbors[node]
    seen = {node, *ring1}
    ring2 = sorted({w for u in ring1 for w in neighbors[u] if w not in seen})
    return tuple(ring1), tuple(ring2)


def _ego_edges(
    nodes: set[int], neighbors: tuple[tuple[int, ...], ...]
) -> list[Edge]:
    edges = set()
    for u in nodes:
        for v in neighbors[u]:
            if v in nodes:
                edges.add(_canonical(u, v))
    return sorted(edges)


def _connected(nodes: set[int], neighbors: tuple[tuple[int, ...], ...]) -> bool:
    if not nodes:
        return True
    start = min(nodes)
    seen = {start}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for other in neighbors[current]:
            if other in nodes and other not in seen:
                seen.add(other)
                queue.append(other)
    return seen == nodes


def classify_niche(
    node: int,
    domains: np.ndarray,
    neighbors: tuple[tuple[int, ...], ...],
    config: SpatialNicheSimulationConfig,
) -> str:
    """Niche subtype of ``node`` from its rooted attributed ego graph."""
    ring1, ring2 = _rings(node, neighbors)
    if not ring1:
        return AMBIGUOUS
    own = int(domains[node])
    foreign1 = [u for u in ring1 if int(domains[u]) != own]
    foreign2 = [u for u in ring2 if int(domains[u]) != own]

    if not foreign1 and not foreign2:
        return "interior"
    if not foreign1:
        share = len(foreign2) / max(len(ring2), 1)
        return "island" if share >= config.island_foreign_fraction else AMBIGUOUS

    ego_nodes = {node, *ring1, *ring2}
    ego_edges = _ego_edges(ego_nodes, neighbors)
    if not ego_edges:
        return AMBIGUOUS
    same_domain_edges = sum(1 for u, v in ego_edges if domains[u] == domains[v])
    assortativity = same_domain_edges / len(ego_edges)
    foreign_nodes = {u for u in ego_nodes if int(domains[u]) != own}
    coherent = (
        _connected(foreign_nodes, neighbors)
        and assortativity >= config.coherence_threshold
    )
    return "interface" if coherent else "mixed"


# ---------------------------------------------------------------------------
# Witness ground truth
# ---------------------------------------------------------------------------


def _shortest_path_tree(
    root: int, neighbors: tuple[tuple[int, ...], ...], hops: int
) -> dict[int, int]:
    """Canonical BFS parents within ``hops`` of ``root``.

    The parent of ``v`` is the smallest-id node of the previous level adjacent
    to ``v``, which makes the tree deterministic.
    """
    parent: dict[int, int] = {}
    level = {root}
    seen = {root}
    for _ in range(hops):
        nxt: set[int] = set()
        for u in sorted(level):
            for v in neighbors[u]:
                if v not in seen and v not in parent:
                    parent[v] = u
                    nxt.add(v)
        seen |= nxt
        level = nxt
    return parent


def _path_edges(node: int, root: int, parent: dict[int, int]) -> list[Edge]:
    edges: list[Edge] = []
    current = node
    while current != root:
        up = parent[current]
        edges.append(_canonical(current, up))
        current = up
    return edges


def niche_witness(
    node: int,
    niche: str,
    domains: np.ndarray,
    neighbors: tuple[tuple[int, ...], ...],
    interaction_edges: tuple[Edge, ...] = (),
) -> tuple[tuple[Edge, ...], tuple[int, ...]]:
    """Target-connected, subtype-specific structural witness for one target.

    Returns ``(edges, nodes)`` as canonical undirected global ids.  Every
    returned edge lies on a path of returned edges back to ``node``, and
    ``node`` is always in the returned node set.
    """
    ring1, ring2 = _rings(node, neighbors)
    parent = _shortest_path_tree(node, neighbors, NICHE_HOPS)
    own = int(domains[node])
    foreign1 = [u for u in ring1 if int(domains[u]) != own]
    foreign2 = [u for u in ring2 if int(domains[u]) != own]

    selected: set[Edge] = set()

    def add_paths(destinations) -> None:
        for destination in destinations:
            if destination in parent:
                selected.update(_path_edges(destination, node, parent))

    if niche == "interior":
        # Two-hop homogeneity defines 'interior', so the witness must carry the
        # two-hop evidence, not only the target's star.
        add_paths(list(ring1) + list(ring2))
    elif niche == "island":
        # The full same-domain 1-hop shell plus the foreign two-hop evidence
        # that separates an island from ordinary interior tissue.
        add_paths(list(ring1))
        add_paths(foreign2)
    elif niche in ("interface", "mixed"):
        # The paths out to the foreign evidence, plus the cross-domain contact
        # edges among those nodes: the contact itself is the configuration.
        add_paths(foreign1 + foreign2)
        reached = {node}
        for u, v in selected:
            reached.add(u)
            reached.add(v)
        for u, v in _ego_edges(reached, neighbors):
            if int(domains[u]) != int(domains[v]):
                selected.add((u, v))
    else:
        raise ValueError(f"no witness is defined for niche {niche!r}")

    # Planted interaction states are part of the configuration in every subtype.
    for u, v in interaction_edges:
        selected.add(_canonical(u, v))
        add_paths([u, v])

    nodes = {node}
    for u, v in selected:
        nodes.add(u)
        nodes.add(v)
    return tuple(sorted(selected)), tuple(sorted(nodes))


# ---------------------------------------------------------------------------
# Expression
# ---------------------------------------------------------------------------


def gene_names(config: SpatialNicheSimulationConfig) -> tuple[str, ...]:
    names: list[str] = []
    for domain in range(config.num_domains):
        for index in range(config.marker_genes_per_domain):
            names.append(f"marker_d{domain}_{index}")
    names.extend(f"nuisance_{index}" for index in range(config.nuisance_genes))
    names.extend(LR_GENE_NAMES)
    return tuple(names)


def _marker_slice(domain: int, config: SpatialNicheSimulationConfig) -> slice:
    width = config.marker_genes_per_domain
    return slice(domain * width, (domain + 1) * width)


# ---------------------------------------------------------------------------
# Target selection and orientation
# ---------------------------------------------------------------------------


def _select_targets(
    domains: np.ndarray,
    niches: tuple[str, ...],
    config: SpatialNicheSimulationConfig,
    rng: np.random.Generator,
) -> list[tuple[int, int, str]]:
    """Round-robin sample up to ``targets_per_domain_niche`` per (domain, niche)."""
    selected: list[tuple[int, int, str]] = []
    for domain in range(config.num_domains):
        for niche in NICHE_SUBTYPES:
            members = [
                node
                for node in range(len(niches))
                if int(domains[node]) == domain and niches[node] == niche
            ]
            if not members:
                continue
            order = rng.permutation(len(members))
            take = min(config.targets_per_domain_niche, len(members))
            for position in sorted(int(order[index]) for index in range(take)):
                selected.append((members[position], domain, niche))
    selected.sort()
    return selected


def _assign_orientations(
    selected: list[tuple[int, int, str]],
    neighbors: tuple[tuple[int, ...], ...],
    config: SpatialNicheSimulationConfig,
) -> dict[int, tuple[str, tuple[int, int]]]:
    """Balanced relay/hub assignment at an equal rate in every (domain, niche) cell.

    Two constraints shape this procedure.

    *Cleanliness.*  Oriented targets claim their whole ``NICHE_HOPS``-ball, so
    no two planted configurations can touch.  Every directional interaction
    state recoverable from the expression matrix is then exactly a planted one,
    which is what makes the ground-truth witness complete.

    *Non-informativeness.*  Every (domain, niche) cell receives exactly the
    same number of oriented targets, split exactly evenly between relay and
    hub.  The joint distribution of (oriented, variant) given a cell is
    therefore identical in every cell, so orientation is conditionally
    independent of the domain given the niche and of the niche given the
    domain.  The only residual dependence is through unequal cell sizes, which
    ``SpatialNicheSection.metadata`` reports as
    ``orientation_rate_by_domain``.

    Packing is greedy, so the common count is capped by the most constrained
    cell and rounded down to an even number; the surplus is released.
    """
    groups: dict[tuple[int, str], list[int]] = {}
    for node, domain, niche in selected:
        groups.setdefault((domain, niche), []).append(node)
    keys = sorted(groups)
    for key in keys:
        groups[key].sort()

    claimed: set[int] = set()
    placed: dict[tuple[int, str], list[tuple[int, tuple[int, int]]]] = {
        key: [] for key in keys
    }
    cursors = {key: 0 for key in keys}
    quotas = {
        key: int(len(groups[key]) * config.orientation_fraction) for key in keys
    }

    progress = True
    round_index = 0
    while progress:
        progress = False
        # Rotate the cell order so no cell is systematically starved of the
        # remaining unclaimed space by the ones that come first alphabetically.
        rotation = keys[round_index % len(keys):] + keys[: round_index % len(keys)]
        round_index += 1
        for key in rotation:
            if len(placed[key]) >= quotas[key]:
                continue
            members = groups[key]
            while cursors[key] < len(members):
                node = members[cursors[key]]
                cursors[key] += 1
                ring1, ring2 = _rings(node, neighbors)
                ball = {node, *ring1, *ring2}
                partners = [u for u in ring1 if u != node]
                if len(partners) < 2 or ball & claimed:
                    continue
                placed[key].append((node, (partners[0], partners[1])))
                claimed |= ball
                progress = True
                break

    # Equal, even count per cell: exact relay/hub balance everywhere.
    common = min((len(placed[key]) for key in keys), default=0)
    common = 2 * (min(common, min(quotas.values()) if quotas else 0) // 2)

    assignment: dict[int, tuple[str, tuple[int, int]]] = {}
    for key in keys:
        for index, (node, partners) in enumerate(placed[key][:common]):
            assignment[node] = ("relay" if index % 2 == 0 else "hub", partners)
    return assignment


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


def generate_section(config: SpatialNicheSimulationConfig) -> SpatialNicheSection:
    """Generate one deterministic tissue section with labelled targets."""
    rng = np.random.default_rng(int(config.seed))
    coords = _jittered_lattice(config, rng)
    edges = _symmetric_knn_edges(coords, config.knn_k)
    neighbors = _adjacency(coords.shape[0], edges)
    domains = _plant_structures(coords, _band_domains(coords, config.num_domains), config, rng)

    niches = tuple(
        classify_niche(node, domains, neighbors, config) for node in range(coords.shape[0])
    )
    selected = _select_targets(domains, niches, config, rng)
    orientation = _assign_orientations(selected, neighbors, config)

    names = gene_names(config)
    num_genes = len(names)
    expression = rng.normal(
        0.0, config.expression_sigma, size=(coords.shape[0], num_genes)
    )
    for domain in range(config.num_domains):
        rows = np.flatnonzero(domains == domain)
        columns = np.arange(num_genes)[_marker_slice(domain, config)]
        expression[np.ix_(rows, columns)] += config.marker_mu

    lr_start = num_genes - len(LR_GENE_NAMES)
    lr_index = {name: lr_start + offset for offset, name in enumerate(LR_GENE_NAMES)}
    expression[:, lr_start:] = rng.normal(
        0.0, config.lr_noise, size=(coords.shape[0], len(LR_GENE_NAMES))
    )

    interactions: dict[int, tuple[Edge, ...]] = {}
    for node, (variant, (sender, receiver)) in sorted(orientation.items()):
        # Identical target expression in both variants: relay needs R_A and
        # L_B at the target, hub needs L_A and L_B, so the target carries the
        # union {L_A, R_A, L_B} and its own vector never reveals the variant.
        for name in ("L_A", "R_A", "L_B"):
            expression[node, lr_index[name]] += config.lr_high
        if variant == "relay":
            # sender ->_A target ->_B receiver
            expression[sender, lr_index["L_A"]] += config.lr_high
        else:
            # target ->_A sender  and  target ->_B receiver
            expression[sender, lr_index["R_A"]] += config.lr_high
        expression[receiver, lr_index["R_B"]] += config.lr_high
        interactions[node] = (
            _canonical(node, sender),
            _canonical(node, receiver),
        )

    targets: list[TargetRecord] = []
    for node, domain, niche in selected:
        variant = orientation.get(node, ("none", None))[0]
        interaction_edges = interactions.get(node, ())
        witness_edges, witness_nodes = niche_witness(
            node, niche, domains, neighbors, interaction_edges
        )
        targets.append(
            TargetRecord(
                node_id=node,
                domain=domain,
                niche=niche,
                orientation=variant,
                witness_edges=witness_edges,
                witness_nodes=witness_nodes,
                interaction_edges=interaction_edges,
            )
        )

    return SpatialNicheSection(
        coords=coords,
        domains=domains.astype(np.int64),
        expression=expression.astype(np.float32),
        gene_names=names,
        edges=edges,
        neighbors=neighbors,
        niches=niches,
        targets=tuple(targets),
        config=config,
    )


def interaction_states(
    section: SpatialNicheSection, threshold: float | None = None
) -> dict[str, tuple[tuple[int, int], ...]]:
    """Recover directed interaction states ``u ->_X v`` from expression alone.

    This is the simulator-side definition applied to the generated matrix: it
    exists so tests can prove that the planted arcs are exactly what the
    thresholding rule recovers, with no privileged bookkeeping.
    """
    if threshold is None:
        threshold = 0.5 * section.config.lr_high
    lr_start = section.num_genes - len(LR_GENE_NAMES)
    index = {name: lr_start + offset for offset, name in enumerate(LR_GENE_NAMES)}
    high = {name: section.expression[:, index[name]] > threshold for name in LR_GENE_NAMES}
    states: dict[str, list[tuple[int, int]]] = {"A": [], "B": []}
    for u, v in section.edges:
        for program in ("A", "B"):
            ligand, receptor = high[f"L_{program}"], high[f"R_{program}"]
            if ligand[u] and receptor[v]:
                states[program].append((u, v))
            if ligand[v] and receptor[u]:
                states[program].append((v, u))
    return {key: tuple(sorted(value)) for key, value in states.items()}
