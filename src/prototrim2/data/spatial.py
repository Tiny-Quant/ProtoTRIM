"""Spatial node-classification adapters: synthetic niches and ego graphs."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph

from ..config import DatasetConfig
from ..model.selection import GraphCandidate
from .bundle import DatasetBundle
from .spatial_geometry import canonical_edge
from .spatial_niche_v0 import AMBIGUOUS, NICHE_HOPS, SpatialNicheSection, generate_section
from .spatial_simulation import SpatialNicheV4CleanSection, generate_clean_sections


# ---------------------------------------------------------------------------
# Spatial niche simulation
# ---------------------------------------------------------------------------


def spatial_niche_examples(section: SpatialNicheSection, ego_hops: int) -> DatasetBundle:
    """Turn one simulated section into target-centred ego-graph examples.

    Each example is the exact computation graph of its target for an
    ``ego_hops``-deep encoder.  Ground truth is mapped from global ids into
    the ego graph's own node and arc ordering; both directed arcs of one
    undirected edge receive the same truth value.
    """
    if ego_hops < NICHE_HOPS:
        raise ValueError(
            f"spatial_niche_v0 niches span {NICHE_HOPS} hops; ego_hops={ego_hops} "
            "cannot contain the ground-truth witness"
        )
    arc_index = torch.from_numpy(section.arc_index())
    expression = torch.from_numpy(section.expression)
    num_nodes = section.num_nodes
    source_graph_id = f"spatial_niche_v0_seed{int(section.config.seed)}"

    examples: list[GraphCandidate] = []
    truth: dict[str, dict[str, np.ndarray]] = {}
    example_metadata: dict[str, dict[str, Any]] = {}
    strata: dict[str, str] = {}
    coordinates: dict[str, np.ndarray] = {}
    node_domains: dict[str, np.ndarray] = {}
    graph_id_by_target: dict[int, str] = {}

    for record in section.targets:
        subset, sub_arcs, mapping, _ = k_hop_subgraph(
            record.node_id,
            ego_hops,
            arc_index,
            relabel_nodes=True,
            num_nodes=num_nodes,
        )
        graph_id = f"sim{int(section.config.seed)}_t{record.node_id:05d}"
        data = Data(
            x=expression[subset].clone(),
            edge_index=sub_arcs.clone(),
            y=torch.tensor(record.domain, dtype=torch.long),
        )
        data.graph_id = graph_id
        data.target_node_index = mapping.reshape(1).clone()
        data.global_node_ids = subset.clone()

        globals_ = subset.tolist()
        witness_nodes = set(record.witness_nodes)
        witness_edges = set(record.witness_edges)
        node_truth = np.asarray([node in witness_nodes for node in globals_], dtype=bool)
        arc_list = sub_arcs.t().tolist()
        edge_truth = np.asarray(
            [
                (
                    min(globals_[u], globals_[v]),
                    max(globals_[u], globals_[v]),
                )
                in witness_edges
                for u, v in arc_list
            ],
            dtype=bool,
        )

        examples.append(
            GraphCandidate(
                graph_id=graph_id,
                label=int(record.domain),
                data=data,
                source_graph_id=source_graph_id,
                target_node_id=int(record.node_id),
            )
        )
        truth[graph_id] = {"node_truth": node_truth, "edge_truth": edge_truth}
        example_metadata[graph_id] = {
            "domain": int(record.domain),
            "niche": record.niche,
            "orientation": record.orientation,
            "target_node_id": int(record.node_id),
            "num_nodes": int(subset.numel()),
            "num_undirected_edges": int(sub_arcs.size(1) // 2),
            "witness_edges": int(len(record.witness_edges)),
        }
        strata[graph_id] = f"domain_{record.domain}:{record.niche}"
        coordinates[graph_id] = section.coords[subset.numpy()].astype(np.float64)
        # Ego-local order: row i corresponds to local node i of this ego graph.
        node_domains[graph_id] = section.domains[subset.numpy()].astype(np.int64)
        graph_id_by_target[int(record.node_id)] = graph_id

    metadata = section.metadata()
    metadata["ego_hops"] = int(ego_hops)
    # Expose the simulator's ALREADY-KNOWN nuisance channels so the noise
    # rejection diagnostic can ask whether the feature masker preferentially
    # discards them.  This is not a feature-rationale ground truth: it only
    # names the genes the simulator deliberately generated as noise.
    metadata["noise_feature_indices"] = [
        index for index, name in enumerate(section.gene_names) if name.startswith("nuisance_")
    ]
    metadata["noise_feature_names"] = [
        name for name in section.gene_names if name.startswith("nuisance_")
    ]
    metadata["signal_feature_indices"] = [
        index for index, name in enumerate(section.gene_names) if name.startswith("marker_")
    ]
    metadata["signal_feature_names"] = [
        name for name in section.gene_names if name.startswith("marker_")
    ]
    return DatasetBundle(
        name="spatial_niche_v0",
        task="node_classification",
        examples=examples,
        num_classes=int(section.config.num_domains),
        input_dim=int(section.num_genes),
        edge_dim=None,
        metadata=metadata,
        truth=truth,
        example_metadata=example_metadata,
        strata=strata,
        coordinates=coordinates,
        node_domains=node_domains,
        global_nodes=_slide_node_table(section, graph_id_by_target),
    )


def _slide_node_table(
    section: SpatialNicheSection, graph_id_by_target: dict[int, str]
) -> dict[str, np.ndarray]:
    """Whole-section node table for spatial overview reporting.

    Covers every tissue node, not only the sampled targets, and distinguishes
    three populations that are easy to conflate:

    ``target``             sampled as a labelled example; receives a prediction
    ``eligible_unsampled`` a well-defined niche, but the per-cell quota was
                           already met, so it is context only
    ``ambiguous``          never eligible to be a target

    This is reporting metadata.  It carries no labels into the model and does
    not change which nodes are evaluated.
    """
    num_nodes = section.num_nodes
    eligibility = np.empty(num_nodes, dtype=object)
    graph_ids = np.empty(num_nodes, dtype=object)
    for node in range(num_nodes):
        if node in graph_id_by_target:
            eligibility[node] = "target"
            graph_ids[node] = graph_id_by_target[node]
        elif section.niches[node] == AMBIGUOUS:
            eligibility[node] = "ambiguous"
            graph_ids[node] = None
        else:
            eligibility[node] = "eligible_unsampled"
            graph_ids[node] = None
    return {
        "global_node_id": np.arange(num_nodes, dtype=np.int64),
        "x": section.coords[:, 0].astype(np.float64),
        "y": section.coords[:, 1].astype(np.float64),
        "gt_domain": section.domains.astype(np.int64),
        "niche": np.asarray(section.niches, dtype=object),
        "eligibility": eligibility,
        "graph_id": graph_ids,
        "edges": np.asarray(section.edges, dtype=np.int64),
    }


def _spatial_niche_bundle(config: DatasetConfig) -> DatasetBundle:
    if config.simulation is None or config.ego_hops is None:
        raise ValueError("spatial_niche_v0 requires dataset.simulation and dataset.ego_hops")
    return spatial_niche_examples(generate_section(config.simulation), config.ego_hops)

def _clean_program_labels(
    assignments: dict[int, tuple[str, ...]], target: int, local_nodes: list[int]
) -> tuple[np.ndarray, dict[str, str]]:
    codes = {name: index for index, name in enumerate(("A", "B", "C", "D", "P", "Q", "R", "S"))}
    labels = np.full(len(local_nodes), 9, dtype=np.int64)
    names: dict[str, str] = {}
    for local, node in enumerate(local_nodes):
        if int(node) == int(target):
            labels[local] = 8
            continue
        programs = assignments.get(int(node))
        if programs:
            labels[local] = codes[programs[0]] if len(programs) == 1 else 10
            names[str(local)] = "+".join(sorted(programs))
    return labels, names


def _clean_section_examples(
    section: SpatialNicheV4CleanSection, ego_hops: int, node_offset: int
) -> tuple[list[GraphCandidate], dict[str, dict[str, Any]], dict[str, dict[str, Any]],
           dict[str, str], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    arc_index = torch.from_numpy(section.arc_index())
    raw_expression = section.expression
    if section.config.standardize_section_features:
        mean = raw_expression.mean(axis=0, keepdims=True)
        std = np.maximum(raw_expression.std(axis=0, keepdims=True), 1e-6)
        expression = ((raw_expression - mean) / std).astype(np.float32)
    else:
        expression = raw_expression.astype(np.float32, copy=False)

    programs_by_node = {
        int(node): tuple(programs)
        for target in section.targets
        for node, programs in target.program_assignments
    }
    predictive_indices = np.asarray(
        sorted(
            int(index)
            for name in ("P", "Q", "R", "S")
            for index in section.feature_groups[f"prog_{name}"]
        ),
        dtype=np.int64,
    )
    context_indices = np.asarray(
        sorted(
            int(index)
            for name in ("A", "B", "C", "D")
            for index in section.feature_groups[f"prog_{name}"]
        ),
        dtype=np.int64,
    )
    background_indices = np.asarray(
        sorted(
            set(section.feature_groups["housekeeping"])
            | set(section.feature_groups["background"])
        ),
        dtype=np.int64,
    )

    examples: list[GraphCandidate] = []
    truth: dict[str, dict[str, Any]] = {}
    example_metadata: dict[str, dict[str, Any]] = {}
    strata: dict[str, str] = {}
    coordinates: dict[str, np.ndarray] = {}
    node_domains: dict[str, np.ndarray] = {}
    graph_id_by_target: dict[int, str] = {}
    for record in section.targets:
        subset, sub_arcs, mapping, _ = k_hop_subgraph(
            record.node_id,
            ego_hops,
            arc_index,
            relabel_nodes=True,
            num_nodes=section.num_nodes,
        )
        local_nodes = [int(node) for node in subset.tolist()]
        local_index = {node: index for index, node in enumerate(local_nodes)}
        target_local = int(mapping.reshape(-1)[0])
        graph_id = f"clean_{section.section_id}_spot{record.node_id:05d}"
        data = Data(
            x=torch.from_numpy(expression[subset.numpy()].copy()),
            edge_index=sub_arcs.clone(),
            y=torch.tensor(record.domain, dtype=torch.long),
        )
        data.graph_id = graph_id
        data.section_id = section.section_id
        data.target_node_index = mapping.reshape(1).clone()
        data.target_node_id = int(record.node_id)
        data.global_node_ids = subset + int(node_offset)

        observed_edges = {
            canonical_edge(int(u), int(v))
            for u, v in sub_arcs.t().tolist()
        }
        core_global = set(record.core_edges)
        connector_global = set(record.root_connector_edges)
        witnesses_global = [set(witness) for witness in record.witnesses]
        ambiguous_global = set(record.ambiguous_edges)

        def local_edges(
            global_edges: set[tuple[int, int]],
            local_index: dict[int, int] = local_index,
        ) -> set[tuple[int, int]]:
            return {
                canonical_edge(local_index[u], local_index[v])
                for u, v in global_edges
                if u in local_index and v in local_index
            }

        core_local = local_edges(core_global)
        connectors_local = local_edges(connector_global)
        witness_local = [local_edges(witness) for witness in witnesses_global]
        potential_local = set().union(*witness_local) if witness_local else set()
        ambiguous_local = local_edges(ambiguous_global)
        background_local = observed_edges - potential_local - ambiguous_local

        def arc_truth(
            edge_set: set[tuple[int, int]], sub_arcs: torch.Tensor = sub_arcs
        ) -> np.ndarray:
            return np.asarray(
                [canonical_edge(int(u), int(v)) in edge_set for u, v in sub_arcs.t().tolist()],
                dtype=bool,
            )

        program_labels, program_label_names = _clean_program_labels(
            programs_by_node, record.node_id, local_nodes
        )
        feature_truth = np.zeros(section.num_genes, dtype=bool)
        feature_truth[predictive_indices] = True
        context_truth = np.zeros(section.num_genes, dtype=bool)
        context_truth[context_indices] = True
        feature_background_truth = np.zeros(section.num_genes, dtype=bool)
        feature_background_truth[background_indices] = True
        informative_nodes = set(record.program_sites)
        context_nodes = set(record.context_sites)
        node_truth = np.asarray([node in informative_nodes for node in local_nodes], dtype=bool)
        neighbor_truth = node_truth.copy()
        neighbor_truth[target_local] = False
        node_role = np.asarray(
            [
                0 if node == record.node_id
                else 1 if node in informative_nodes
                else 2 if node in context_nodes
                else 3
                for node in local_nodes
            ],
            dtype=np.int64,
        )
        empty_arc_truth = np.zeros(sub_arcs.size(1), dtype=bool)
        truth[graph_id] = {
            "edge_truth": arc_truth(potential_local),
            "core_edge_truth": arc_truth(core_local),
            "root_connector_truth": arc_truth(connectors_local),
            "full_sufficient_truth": arc_truth(potential_local),
            "potential_rationale_edge_truth": arc_truth(potential_local),
            "background_edge_truth": arc_truth(background_local),
            "ambiguous_edge_truth": arc_truth(ambiguous_local),
            "witness_family_0_truth": (
                arc_truth(witness_local[0]) if witness_local else empty_arc_truth.copy()
            ),
            "witness_family_1_truth": (
                arc_truth(witness_local[1]) if len(witness_local) > 1 else empty_arc_truth.copy()
            ),
            "witness_family_2_truth": (
                arc_truth(witness_local[2]) if len(witness_local) > 2 else empty_arc_truth.copy()
            ),
            "witness_family_3_truth": (
                arc_truth(witness_local[3]) if len(witness_local) > 3 else empty_arc_truth.copy()
            ),
            "node_truth": node_truth,
            "neighbor_truth": neighbor_truth,
            "node_role": node_role,
            "feature_truth": feature_truth,
            "context_truth": context_truth,
            "background_truth": feature_background_truth,
            "program_label": program_labels,
            "anchor": np.asarray(target_local, dtype=np.int64),
        }
        global_target = int(record.node_id) + int(node_offset)
        global_assignments = {
            int(node) + int(node_offset): list(programs)
            for node, programs in record.program_assignments
        }
        example_metadata[graph_id] = {
            "section_id": section.section_id,
            "spot_id": int(record.node_id),
            "global_target_node_id": global_target,
            "target_node_id": global_target,
            "target_local_id": target_local,
            "domain": int(record.domain),
            "archetype": record.archetype,
            "niche": record.archetype,
            "active_pairs": [list(pair) for pair in record.active_pairs],
            "active_pair": None if record.active_pair is None else list(record.active_pair),
            "program_sites": [int(node) + node_offset for node in record.program_sites],
            "context_sites": [int(node) + node_offset for node in record.context_sites],
            "hub": None if record.hub is None else int(record.hub) + node_offset,
            "program_assignments": global_assignments,
            "program_label_names": program_label_names,
            "core_edges": [
                [int(node) + int(node_offset) for node in edge]
                for edge in record.core_edges
            ],
            "root_connector_edges": [
                [int(node) + int(node_offset) for node in edge]
                for edge in record.root_connector_edges
            ],
            "witnesses": [
                [
                    [int(node) + int(node_offset) for node in edge]
                    for edge in witness
                ]
                for witness in record.witnesses
            ],
            "ambiguous_edges": [
                [int(node) + int(node_offset) for node in edge]
                for edge in record.ambiguous_edges
            ],
            "num_nodes": int(subset.numel()),
            "num_undirected_edges": int(sub_arcs.size(1) // 2),
            "library_size": int(section.library_sizes[record.node_id]),
        }
        examples.append(
            GraphCandidate(
                graph_id=graph_id,
                label=int(record.domain),
                data=data,
                source_graph_id=f"spatial_niche_v4_clean_{section.section_id}",
                target_node_id=int(record.node_id),
            )
        )
        strata[graph_id] = f"domain_{record.domain}:{record.archetype}"
        coordinates[graph_id] = section.coords[subset.numpy()].astype(np.float64)
        local_domains = np.full(int(subset.numel()), -1, dtype=np.int64)
        local_domains[target_local] = int(record.domain)
        node_domains[graph_id] = local_domains
        graph_id_by_target[int(record.node_id)] = graph_id

    eligibility = np.empty(section.num_nodes, dtype=object)
    graph_ids = np.empty(section.num_nodes, dtype=object)
    niches = np.empty(section.num_nodes, dtype=object)
    archetype_by_node = {record.node_id: record.archetype for record in section.targets}
    for node in range(section.num_nodes):
        graph_id = graph_id_by_target.get(node)
        if graph_id is None:
            eligibility[node] = "eligible_unsampled"
            graph_ids[node] = None
            niches[node] = "context"
        else:
            eligibility[node] = "target"
            graph_ids[node] = graph_id
            niches[node] = archetype_by_node[node]
    global_node_table = {
        "global_node_id": np.arange(node_offset, node_offset + section.num_nodes, dtype=np.int64),
        "local_node_id": np.arange(section.num_nodes, dtype=np.int64),
        "section_id": np.full(section.num_nodes, section.section_id, dtype=object),
        "x": section.coords[:, 0].astype(np.float64),
        "y": section.coords[:, 1].astype(np.float64),
        "gt_domain": section.domains.astype(np.int64),
        "niche": niches,
        "eligibility": eligibility,
        "graph_id": graph_ids,
        "edges": np.asarray(section.edges, dtype=np.int64) + int(node_offset),
    }
    return examples, truth, example_metadata, strata, coordinates, node_domains, global_node_table


def _spatial_niche_v4_clean_bundle(config: DatasetConfig) -> DatasetBundle:
    if config.simulation_v4 is None or config.ego_hops is None:
        raise ValueError("spatial_niche_v4_clean requires simulation_v4 and ego_hops")
    sections = generate_clean_sections(config.simulation_v4)
    examples: list[GraphCandidate] = []
    truth: dict[str, dict[str, Any]] = {}
    example_metadata: dict[str, dict[str, Any]] = {}
    strata: dict[str, str] = {}
    coordinates: dict[str, np.ndarray] = {}
    node_domains: dict[str, np.ndarray] = {}
    node_tables: list[dict[str, np.ndarray]] = []
    offsets: dict[str, int] = {}
    offset = 0
    for section in sections:
        offsets[section.section_id] = offset
        local = _clean_section_examples(section, int(config.ego_hops), offset)
        examples.extend(local[0])
        truth.update(local[1])
        example_metadata.update(local[2])
        strata.update(local[3])
        coordinates.update(local[4])
        node_domains.update(local[5])
        node_tables.append(local[6])
        offset += section.num_nodes

    first = sections[0]
    gene_names = list(first.gene_names)
    feature_groups = {name: list(indices) for name, indices in first.feature_groups.items()}
    predictive = sorted(
        int(index)
        for name in ("P", "Q", "R", "S")
        for index in feature_groups[f"prog_{name}"]
    )
    context = sorted(
        int(index)
        for name in ("A", "B", "C", "D")
        for index in feature_groups[f"prog_{name}"]
    )
    feature_background = sorted(
        set(feature_groups["housekeeping"]) | set(feature_groups["background"])
    )
    metadata: dict[str, Any] = {
        "generator": "spatial_niche_v4_clean",
        "simulation_config": asdict(config.simulation_v4),
        "num_sections": len(sections),
        "section_ids": [section.section_id for section in sections],
        "section_hashes": {section.section_id: section.data_hash() for section in sections},
        "num_nodes": sum(section.num_nodes for section in sections),
        "num_edges": sum(len(section.edges) for section in sections),
        "num_targets": len(examples),
        "num_domains": int(config.simulation_v4.num_domains),
        "class_names": {
            str(index): f"domain_{index}" for index in range(int(config.simulation_v4.num_domains))
        },
        "truth_provenance": {
            "edge": "validated_root_visible_relation_and_support_union",
            "core": "class_defining_molecular_relationship",
            "background": "observed_edges_outside_all_validated_explanations",
            "ambiguous": "excluded_from_background_scoring",
            "feature": "P_Q_R_S_program_gene_groups",
            "context_feature": "A_B_C_D_context_program_groups",
            "background_feature": "housekeeping_and_background_genes",
        },
        "num_genes": len(gene_names),
        "gene_names": gene_names,
        "feature_groups": feature_groups,
        "predictive_feature_indices": predictive,
        "context_feature_indices": context,
        "background_feature_indices": feature_background,
        "normalization": {
            "type": (
                "log1p_counts_per_10k_then_section_zscore"
                if config.simulation_v4.standardize_section_features
                else "log1p_counts_per_10k"
            ),
            "target_sum": float(config.simulation_v4.normalization_target),
        },
        "ego_hops": int(config.ego_hops),
        "section_offsets": offsets,
        "sections": [section.metadata() for section in sections],
        "target_counts": {
            key: int(sum(1 for item in examples if strata[item.graph_id] == key))
            for key in sorted(set(strata.values()))
        },
    }
    global_nodes = {
        key: np.concatenate([table[key] for table in node_tables], axis=0)
        for key in node_tables[0]
    }
    metadata["expression_moments"] = {
        section_id: {
            "representation": (
                "section_zscore_log1p_per_10k"
                if config.simulation_v4.standardize_section_features
                else "log1p_per_10k"
            ),
            "raw_mean": section.expression.mean(axis=0).astype(float).tolist(),
            "raw_std": section.expression.std(axis=0).astype(float).tolist(),
        }
        for section_id, section in zip(metadata["section_ids"], sections, strict=True)
    }
    return DatasetBundle(
        name="spatial_niche_v4_clean",
        task="node_classification",
        examples=examples,
        num_classes=int(config.simulation_v4.num_domains),
        input_dim=len(gene_names),
        edge_dim=None,
        metadata=metadata,
        truth=truth,
        example_metadata=example_metadata,
        strata=strata,
        coordinates=coordinates,
        node_domains=node_domains,
        global_nodes=global_nodes,
    )



LOADERS = {
    "spatial_niche_v0": _spatial_niche_bundle,
    "spatial_niche_v4_clean": _spatial_niche_v4_clean_bundle,
}
