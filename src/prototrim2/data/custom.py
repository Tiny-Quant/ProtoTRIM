"""User-prepared custom datasets: trusted PyG graphs and spatial arrays."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph

from ..config import DatasetConfig
from ..model.selection import GraphCandidate
from .bundle import DatasetBundle, sha256_file


# ---------------------------------------------------------------------------
# Custom user-prepared datasets
# ---------------------------------------------------------------------------

CUSTOM_GRAPH_SCHEMA = "prototrim2.custom_graph.v1"
CUSTOM_SPATIAL_SCHEMA = "prototrim2.custom_spatial.v1"


def _custom_artifact(config: DatasetConfig) -> Path:
    custom = config.custom
    if custom is None:
        raise ValueError("dataset.custom is required for dataset.name='custom'")
    artifact = Path(custom.artifact_path)
    if artifact.is_dir():
        for name in ("dataset.pt", "dataset.npz"):
            candidate = artifact / name
            if candidate.is_file():
                artifact = candidate
                break
        else:
            raise FileNotFoundError(
                f"no dataset.pt or dataset.npz in custom dataset directory {artifact}"
            )
    if not artifact.is_file():
        raise FileNotFoundError(
            f"custom dataset artifact not found at {artifact}; "
            "run scripts/import_data.py first"
        )
    if custom.artifact_sha256 is not None:
        observed = sha256_file(artifact)
        if observed != custom.artifact_sha256:
            raise ValueError(
                f"custom dataset artifact SHA-256 mismatch for {artifact}: "
                f"expected {custom.artifact_sha256}, observed {observed}"
            )
    return artifact


def _custom_bundle(config: DatasetConfig) -> DatasetBundle:
    artifact = _custom_artifact(config)
    if artifact.suffix == ".pt":
        return _custom_graph_bundle(artifact)
    if artifact.suffix == ".npz":
        return _custom_spatial_bundle(config, artifact)
    raise ValueError(
        f"unsupported custom artifact {artifact.name!r}; expected dataset.pt or dataset.npz"
    )


def _custom_graph_bundle(artifact: Path) -> DatasetBundle:
    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema_version") != CUSTOM_GRAPH_SCHEMA:
        raise ValueError(f"{artifact} is not a {CUSTOM_GRAPH_SCHEMA} artifact")
    if payload.get("task") != "graph_classification":
        raise ValueError(
            f"custom graph artifact declares task {payload.get('task')!r}; "
            "expected 'graph_classification'"
        )
    graphs = payload.get("graphs") or []
    if not graphs:
        raise ValueError("custom graph artifact contains no graphs")

    candidates: list[GraphCandidate] = []
    truth: dict[str, dict[str, np.ndarray | None]] = {}
    for index, record in enumerate(graphs):
        graph_id = str(record.get("graph_id") or f"custom_{index:05d}")
        x = record.get("x")
        edge_index = record.get("edge_index")
        if x is None or edge_index is None:
            raise ValueError(f"custom graph {graph_id!r} requires x and edge_index")
        data = Data(
            x=torch.as_tensor(x).clone(),
            edge_index=torch.as_tensor(edge_index).long().clone(),
            y=torch.tensor(int(record["y"]), dtype=torch.long),
        )
        edge_attr = record.get("edge_attr")
        if edge_attr is not None:
            data.edge_attr = torch.as_tensor(edge_attr).clone()
        candidates.append(GraphCandidate(graph_id, int(record["y"]), data))
        node_truth = record.get("node_truth")
        edge_truth = record.get("edge_truth")
        if node_truth is not None or edge_truth is not None:
            record_truth: dict[str, np.ndarray] = {}
            if node_truth is not None:
                record_truth["node_truth"] = np.asarray(node_truth, dtype=bool)
            if edge_truth is not None:
                record_truth["edge_truth"] = np.asarray(edge_truth, dtype=bool)
            truth[graph_id] = record_truth

    num_classes = int(
        payload.get("num_classes") or (max(item.label for item in candidates) + 1)
    )
    edge_attr = candidates[0].data.edge_attr
    return DatasetBundle(
        name="custom",
        task="graph_classification",
        examples=candidates,
        num_classes=num_classes,
        input_dim=int(candidates[0].data.x.size(1)),
        edge_dim=None if edge_attr is None else int(edge_attr.size(1)),
        metadata={
            "source": "custom",
            "artifact": str(artifact),
            "class_names": dict(payload.get("class_names") or {}),
        },
        truth=truth,
    )


def _custom_spatial_bundle(config: DatasetConfig, artifact: Path) -> DatasetBundle:
    if config.ego_hops is None:
        raise ValueError("custom spatial datasets require dataset.ego_hops")
    with np.load(artifact, allow_pickle=False) as arrays:
        if arrays.get("schema_version", np.asarray(CUSTOM_SPATIAL_SCHEMA)).item() != (
            CUSTOM_SPATIAL_SCHEMA
        ):
            raise ValueError(f"{artifact} is not a {CUSTOM_SPATIAL_SCHEMA} artifact")
        for key in ("features", "edge_index", "labels"):
            if key not in arrays:
                raise ValueError(f"custom spatial artifact is missing {key!r}")
        features = arrays["features"].astype(np.float32)
        edge_index = arrays["edge_index"].astype(np.int64)
        labels = arrays["labels"].astype(np.int64)
        coordinates = (
            arrays["coordinates"].astype(np.float64) if "coordinates" in arrays else None
        )
        sections = (
            arrays["sections"].astype(np.int64)
            if "sections" in arrays
            else np.zeros(features.shape[0], dtype=np.int64)
        )
        targets = (
            arrays["targets"].astype(bool)
            if "targets" in arrays
            else np.ones(features.shape[0], dtype=bool)
        )
        gene_names = (
            [str(value) for value in arrays["gene_names"]] if "gene_names" in arrays else []
        )
        class_names = (
            {str(index): str(value) for index, value in enumerate(arrays["class_names"])}
            if "class_names" in arrays
            else {}
        )
        node_truth = (
            arrays["node_truth"].astype(bool) if "node_truth" in arrays else None
        )
        edge_truth = (
            arrays["edge_truth"].astype(bool) if "edge_truth" in arrays else None
        )
        noise_indices = (
            arrays["noise_feature_indices"].astype(np.int64).tolist()
            if "noise_feature_indices" in arrays
            else None
        )

    num_nodes = int(features.shape[0])
    if features.ndim != 2 or num_nodes == 0:
        raise ValueError("custom spatial features must be a non-empty [N, F] array")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("custom spatial edge_index must be [2, E]")
    if labels.shape != (num_nodes,):
        raise ValueError("custom spatial labels must be [N]")
    if sections.shape != (num_nodes,) or targets.shape != (num_nodes,):
        raise ValueError("custom spatial sections/targets must be [N]")
    if coordinates is not None and coordinates.shape != (num_nodes, 2):
        raise ValueError("custom spatial coordinates must be [N, 2]")
    if edge_index.size and (
        int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes
    ):
        raise ValueError("custom spatial edge_index contains an out-of-range node index")
    if node_truth is not None and node_truth.shape != (num_nodes,):
        raise ValueError("custom spatial node_truth must be [N]")
    if edge_truth is not None and edge_truth.shape != (edge_index.shape[1],):
        raise ValueError("custom spatial edge_truth must be [E]")

    examples: list[GraphCandidate] = []
    truth: dict[str, dict[str, Any]] = {}
    example_metadata: dict[str, dict[str, Any]] = {}
    strata: dict[str, str] = {}
    out_coordinates: dict[str, np.ndarray] = {}
    node_domains: dict[str, np.ndarray] = {}
    node_tables: list[dict[str, np.ndarray]] = []
    offset = 0
    for section in sorted(set(sections.tolist())):
        nodes = np.nonzero(sections == section)[0]
        if nodes.size == 0:
            continue
        local_of = {int(node): index for index, node in enumerate(nodes)}
        in_section = np.isin(edge_index[0], nodes) & np.isin(edge_index[1], nodes)
        section_arcs = edge_index[:, in_section]
        original_arc_indices = np.nonzero(in_section)[0]
        arcs_local = np.asarray(
            [[local_of[int(u)], local_of[int(v)]] for u, v in section_arcs.T],
            dtype=np.int64,
        ).reshape(2, -1)
        arc_tensor = torch.from_numpy(arcs_local)
        graph_id_by_target: dict[int, str] = {}
        for target in nodes[targets[nodes]]:
            target = int(target)
            subset, sub_arcs, mapping, edge_mask = k_hop_subgraph(
                local_of[target],
                int(config.ego_hops),
                arc_tensor,
                relabel_nodes=True,
                num_nodes=int(nodes.size),
            )
            selected = nodes[subset.numpy()]
            graph_id = f"custom_s{section}_t{target:05d}"
            data = Data(
                x=torch.from_numpy(features[selected]).clone(),
                edge_index=sub_arcs.clone(),
                y=torch.tensor(int(labels[target]), dtype=torch.long),
            )
            data.graph_id = graph_id
            data.target_node_index = mapping.reshape(1).clone()
            data.global_node_ids = torch.from_numpy(selected).clone()
            data.section_id = int(section)
            data.target_node_id = target
            examples.append(
                GraphCandidate(
                    graph_id=graph_id,
                    label=int(labels[target]),
                    data=data,
                    source_graph_id=f"custom_section_{section}",
                    target_node_id=target,
                )
            )
            if node_truth is not None or edge_truth is not None:
                record_truth: dict[str, np.ndarray] = {}
                if node_truth is not None:
                    record_truth["node_truth"] = node_truth[selected]
                if edge_truth is not None:
                    record_truth["edge_truth"] = edge_truth[
                        original_arc_indices[edge_mask.numpy()]
                    ]
                truth[graph_id] = record_truth
            example_metadata[graph_id] = {
                "domain": int(labels[target]),
                "target_node_id": target,
                "section_id": int(section),
                "num_nodes": int(selected.size),
                "num_undirected_edges": int(sub_arcs.size(1) // 2),
            }
            strata[graph_id] = f"domain_{int(labels[target])}"
            if coordinates is not None:
                out_coordinates[graph_id] = coordinates[selected]
            node_domains[graph_id] = labels[selected]
            graph_id_by_target[target] = graph_id

        node_tables.append(
            {
                "global_node_id": nodes.astype(np.int64),
                "x": (
                    np.zeros(nodes.size, dtype=np.float64)
                    if coordinates is None
                    else coordinates[nodes, 0]
                ),
                "y": (
                    np.zeros(nodes.size, dtype=np.float64)
                    if coordinates is None
                    else coordinates[nodes, 1]
                ),
                "gt_domain": labels[nodes].astype(np.int64),
                "niche": np.asarray(["unknown"] * nodes.size, dtype=object),
                "eligibility": np.asarray(
                    [
                        "target" if int(node) in graph_id_by_target else "context"
                        for node in nodes
                    ],
                    dtype=object,
                ),
                "graph_id": np.asarray(
                    [graph_id_by_target.get(int(node)) for node in nodes], dtype=object
                ),
            }
        )
        offset += int(nodes.size)

    if not examples:
        raise ValueError("custom spatial dataset produced no target examples")
    global_nodes = (
        {
            key: np.concatenate([table[key] for table in node_tables], axis=0)
            for key in node_tables[0]
        }
        if node_tables
        else None
    )
    metadata: dict[str, Any] = {
        "generator": "custom_spatial",
        "artifact": str(artifact),
        "ego_hops": int(config.ego_hops),
        "num_sections": int(len(set(sections.tolist()))),
        "num_nodes": num_nodes,
        "num_genes": int(features.shape[1]),
        "gene_names": gene_names,
        "class_names": class_names,
        "truth_provenance": (
            {"node": "user_provided", "edge": "user_provided"}
            if truth
            else {"status": "no ground-truth rationale supplied"}
        ),
        "normalization": {"type": "user_provided"},
        "data_hash": _content_hash(features, edge_index, labels),
        "section_offsets": {
            int(section): int(np.nonzero(sections == section)[0][0])
            for section in sorted(set(sections.tolist()))
        },
    }
    if noise_indices is not None:
        metadata["noise_feature_indices"] = noise_indices
    return DatasetBundle(
        name="custom",
        task="node_classification",
        examples=examples,
        num_classes=int(labels.max()) + 1,
        input_dim=int(features.shape[1]),
        edge_dim=None,
        metadata=metadata,
        truth=truth,
        example_metadata=example_metadata,
        strata=strata,
        coordinates=out_coordinates,
        node_domains=node_domains,
        global_nodes=global_nodes,
    )


def _content_hash(features: np.ndarray, edge_index: np.ndarray, labels: np.ndarray) -> str:
    digest = hashlib.sha256()
    for name, value in (("features", features), ("edge_index", edge_index), ("labels", labels)):
        array = np.ascontiguousarray(value)
        digest.update(name.encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


LOADERS = {
    "custom": _custom_bundle,
}
