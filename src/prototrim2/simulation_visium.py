"""Conventional Visium-like spot simulation for spatial_niche_v1.

This module owns the v1 observation model.  The v0 Gaussian simulation remains
in ``simulation.py`` and is not reinterpreted or migrated here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .config import SpatialNicheSimulationConfig, SpatialNicheV1SimulationConfig
from .simulation import (
    NICHE_HOPS,
    Edge,
    TargetRecord,
    _adjacency,
    _band_domains,
    _plant_structures,
    _select_targets,
    classify_niche,
    niche_witness,
)


@dataclass(frozen=True)
class VisiumNicheSection:
    """One spot-level section with raw counts, model features, and truth."""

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
    niches: tuple[str, ...]
    targets: tuple[TargetRecord, ...]
    library_sizes: np.ndarray
    config: SpatialNicheV1SimulationConfig

    @property
    def num_nodes(self) -> int:
        return int(self.coords.shape[0])

    @property
    def num_genes(self) -> int:
        return len(self.gene_names)

    def arc_index(self) -> np.ndarray:
        if not self.edges:
            return np.zeros((2, 0), dtype=np.int64)
        array = np.asarray(self.edges, dtype=np.int64)
        return np.concatenate([array.T, array[:, ::-1].T], axis=1)

    def data_hash(self) -> str:
        """Hash raw observations, model inputs, spatial identity, and truth."""
        hasher = hashlib.sha256()
        hasher.update(self.section_id.encode("utf-8"))
        hasher.update(np.ascontiguousarray(self.coords, dtype=np.float64).tobytes())
        hasher.update(np.ascontiguousarray(self.domains, dtype=np.int64).tobytes())
        hasher.update(np.ascontiguousarray(self.counts, dtype=np.int32).tobytes())
        hasher.update(np.ascontiguousarray(self.expression, dtype=np.float32).tobytes())
        hasher.update(np.ascontiguousarray(self.library_sizes, dtype=np.int64).tobytes())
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
        result: dict[str, int] = {}
        for target in self.targets:
            key = f"domain_{target.domain}:{target.niche}"
            result[key] = result.get(key, 0) + 1
        return result

    def metadata(self) -> dict[str, Any]:
        detected = np.count_nonzero(self.counts, axis=1)
        return {
            "generator": "spatial_niche_v1_visium_spots",
            "section_id": self.section_id,
            "section_seed": self.section_seed,
            "coordinate_units": "micrometers",
            "spot_pitch_um": float(self.config.spot_pitch_um),
            "niche_hops": NICHE_HOPS,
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
            "library_size_median": float(np.median(self.library_sizes)),
            "library_size_mean": float(np.mean(self.library_sizes)),
            "detected_genes_per_spot_median": float(np.median(detected)),
            "detected_genes_per_spot_mean": float(np.mean(detected)),
            "data_hash": self.data_hash(),
        }


def gene_features(
    config: SpatialNicheV1SimulationConfig,
) -> tuple[tuple[str, ...], dict[str, tuple[int, ...]]]:
    """Return stable feature order and explicit biological/technical roles."""
    names: list[str] = []
    groups: dict[str, tuple[int, ...]] = {}
    markers: list[int] = []
    for domain in range(config.num_domains):
        for gene in range(config.marker_genes_per_domain):
            markers.append(len(names))
            names.append(f"domain_marker_d{domain}_{gene:02d}")
    groups["domain_marker"] = tuple(markers)

    program_indices: list[int] = []
    for gene in range(config.program_genes):
        program_indices.append(len(names))
        names.append(f"spatial_program_{gene:03d}")
    groups["structured_program"] = tuple(program_indices)

    housekeeping_indices: list[int] = []
    for gene in range(config.housekeeping_genes):
        housekeeping_indices.append(len(names))
        names.append(f"housekeeping_{gene:03d}")
    groups["housekeeping"] = tuple(housekeeping_indices)

    background_indices: list[int] = []
    for gene in range(config.background_genes):
        background_indices.append(len(names))
        names.append(f"background_{gene:04d}")
    groups["background"] = tuple(background_indices)
    return tuple(names), groups


def _hex_spot_graph(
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


def _smooth_programs(
    neighbors: tuple[tuple[int, ...], ...],
    count: int,
    smoothing_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Spatially smooth, label-independent spot programs."""
    values = rng.normal(size=(len(neighbors), count))
    for _ in range(smoothing_steps):
        updated = values.copy()
        for node, adjacent in enumerate(neighbors):
            if adjacent:
                updated[node] = 0.5 * values[node] + 0.5 * values[list(adjacent)].mean(axis=0)
        values = updated
    values -= values.mean(axis=0, keepdims=True)
    values /= np.maximum(values.std(axis=0, keepdims=True), 1e-6)
    return values.astype(np.float32)


def _count_matrix(
    domains: np.ndarray,
    neighbors: tuple[tuple[int, ...], ...],
    config: SpatialNicheV1SimulationConfig,
    rng: np.random.Generator,
    feature_groups: dict[str, tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample overdispersed spot counts, then make the fixed model transform."""
    num_nodes = len(domains)
    num_genes = config.num_genes
    log_abundance = rng.normal(0.0, config.gene_abundance_log_sd, size=num_genes)

    marker_indices = np.asarray(feature_groups["domain_marker"], dtype=np.int64)
    program_indices = np.asarray(feature_groups["structured_program"], dtype=np.int64)
    housekeeping_indices = np.asarray(feature_groups["housekeeping"], dtype=np.int64)
    background_indices = np.asarray(feature_groups["background"], dtype=np.int64)
    log_abundance[marker_indices] += config.marker_baseline_log_offset
    log_abundance[program_indices] += config.program_baseline_log_offset
    log_abundance[housekeeping_indices] += config.housekeeping_baseline_log_offset
    log_abundance[background_indices] += config.background_baseline_log_offset

    section_effect = rng.normal(0.0, config.section_batch_log_sd, size=num_genes)
    log_abundance += section_effect

    # A spot contains a mixture of its own domain and immediate neighboring
    # domains. The label remains the center spot's predominant domain.
    composition = np.zeros((num_nodes, config.num_domains), dtype=np.float32)
    for node, adjacent in enumerate(neighbors):
        own_weight = 1.0 - config.neighbor_mixture_weight
        composition[node, int(domains[node])] += own_weight
        if adjacent:
            for other in adjacent:
                composition[node, int(domains[other])] += (
                    config.neighbor_mixture_weight / len(adjacent)
                )
        else:
            composition[node, int(domains[node])] = 1.0

    # Capture spots aggregate multiple cells. Draw a noisy spot-level cell
    # composition around local domain composition, plus a small ambient mixture.
    prior = (
        (1.0 - config.ambient_domain_fraction) * composition
        + config.ambient_domain_fraction / config.num_domains
    )
    alpha = np.maximum(prior * config.spot_mixture_concentration, 1e-4)
    spot_composition = np.stack([rng.dirichlet(row) for row in alpha]).astype(np.float32)

    log_weights = np.broadcast_to(log_abundance, (num_nodes, num_genes)).copy()
    marker_offset = 0
    for domain in range(config.num_domains):
        columns = slice(
            marker_offset,
            marker_offset + config.marker_genes_per_domain,
        )
        log_weights[:, columns] += (
            config.marker_log_fold_change * spot_composition[:, domain, None]
        )
        marker_offset += config.marker_genes_per_domain

    if config.program_genes:
        activities = _smooth_programs(
            neighbors,
            config.program_count,
            config.program_smoothing_steps,
            rng,
        )
        gene_program = np.arange(config.program_genes) % config.program_count
        loadings = rng.normal(0.0, config.program_loading_sd, size=config.program_genes)
        program_effect = (
            config.program_log_effect_sd
            * activities[:, gene_program]
            * loadings[None, :]
        )
        log_weights[:, program_indices] += program_effect

    log_weights -= log_weights.max(axis=1, keepdims=True)
    probabilities = np.exp(log_weights)
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    sigma = config.library_size_log_sd
    library_sizes = np.maximum(
        1,
        np.rint(
            rng.lognormal(
                mean=np.log(config.library_size_median),
                sigma=sigma,
                size=num_nodes,
            )
        ),
    ).astype(np.int64)

    expected_counts = probabilities * library_sizes[:, None]
    gamma_rates = rng.gamma(
        shape=config.count_dispersion,
        scale=expected_counts / config.count_dispersion,
    )
    counts = rng.poisson(gamma_rates).astype(np.int32)
    observed_library_sizes = counts.sum(axis=1).astype(np.int64)
    denominator = np.maximum(observed_library_sizes[:, None], 1).astype(np.float32)

    normalized = np.log1p(
        counts.astype(np.float32)
        / denominator
        * float(config.normalization_target)
    ).astype(np.float32)
    return counts, normalized, observed_library_sizes


def _geometry_config(
    config: SpatialNicheV1SimulationConfig, seed: int
) -> SpatialNicheSimulationConfig:
    """Use the v0 label/witness rules without its expression or LR codewords."""
    return SpatialNicheSimulationConfig(
        seed=seed,
        n_side=config.n_side,
        jitter=0.0,
        knn_k=6,
        num_domains=config.num_domains,
        marker_genes_per_domain=1,
        marker_mu=0.01,
        nuisance_genes=0,
        expression_sigma=1.0,
        lr_high=1.0,
        lr_noise=0.0,
        mixed_patches=config.mixed_patches,
        mixed_patch_radius_scale=config.mixed_patch_radius_scale,
        islands=config.islands,
        island_radius_scale=config.island_radius_scale,
        island_foreign_fraction=config.island_foreign_fraction,
        coherence_threshold=config.coherence_threshold,
        orientation_fraction=0.0,
        targets_per_domain_niche=config.targets_per_domain_niche,
    )


def generate_visium_section(
    config: SpatialNicheV1SimulationConfig, section_index: int
) -> VisiumNicheSection:
    """Generate one deterministic spot section with Visium-like counts."""
    if not 0 <= section_index < config.num_sections:
        raise ValueError("section_index is outside simulation_v1.num_sections")
    child = np.random.SeedSequence([int(config.seed), int(section_index)])
    geometry_seed, expression_seed = child.spawn(2)
    section_seed = int(child.generate_state(1, dtype=np.uint32)[0])
    geometry_rng = np.random.default_rng(geometry_seed)
    expression_rng = np.random.default_rng(expression_seed)
    section_id = f"section_{section_index:03d}"

    coords_um, edges = _hex_spot_graph(config.n_side, config.spot_pitch_um)
    neighbors = _adjacency(coords_um.shape[0], edges)
    structure_coords = coords_um / (config.n_side * config.spot_pitch_um)
    domain_coords = structure_coords.copy()
    domain_coords[:, 1] /= max(float(domain_coords[:, 1].max()), 1e-12)
    geometry_config = _geometry_config(
        config, int(geometry_seed.generate_state(1, dtype=np.uint32)[0])
    )
    domains = _plant_structures(
        structure_coords,
        _band_domains(domain_coords, config.num_domains),
        geometry_config,
        geometry_rng,
    )
    niches = tuple(
        classify_niche(node, domains, neighbors, geometry_config)
        for node in range(len(domains))
    )
    selected = _select_targets(domains, niches, geometry_config, geometry_rng)
    targets: list[TargetRecord] = []
    for node, domain, niche in selected:
        witness_edges, witness_nodes = niche_witness(
            node, niche, domains, neighbors
        )
        targets.append(
            TargetRecord(
                node_id=node,
                domain=domain,
                niche=niche,
                orientation="none",
                witness_edges=witness_edges,
                witness_nodes=witness_nodes,
                interaction_edges=(),
            )
        )

    gene_names, feature_groups = gene_features(config)
    counts, expression, library_sizes = _count_matrix(
        domains, neighbors, config, expression_rng, feature_groups
    )
    return VisiumNicheSection(
        section_id=section_id,
        section_seed=section_seed,
        coords=coords_um,
        domains=domains.astype(np.int64),
        counts=counts,
        expression=expression,
        gene_names=gene_names,
        feature_groups=feature_groups,
        edges=edges,
        neighbors=neighbors,
        niches=niches,
        targets=tuple(targets),
        library_sizes=library_sizes,
        config=config,
    )


def generate_visium_sections(
    config: SpatialNicheV1SimulationConfig,
) -> tuple[VisiumNicheSection, ...]:
    """Generate all configured sections in stable section-index order."""
    return tuple(
        generate_visium_section(config, index)
        for index in range(config.num_sections)
    )
