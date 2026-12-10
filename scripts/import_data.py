#!/usr/bin/env python
"""Import user-provided graph or spatial data as a ProtoTRIM2 dataset artifact.

Graph classification (trusted PyTorch Geometric objects):
    uv run python scripts/import_data.py graph \
        --input graphs.pt --output data/my_graphs --trusted

The input ``.pt`` must hold a ``torch_geometric.data.Data`` object, a list of
them, or ``{"graphs": [...], "class_names": {...}}``.  ``--trusted`` is
required because loading PyG objects executes pickle.

Spatial node classification (portable arrays):
    uv run python scripts/import_data.py spatial \
        --input raw_spatial --output data/my_spatial --knn 6

The input directory contains:

    features.npy or features.npz (key ``features``)   [N, F] float
    labels.npy                                        [N] int
    coordinates.npy                                   [N, 2] (recommended)
    edge_index.npy                                    [2, E] (optional; kNN otherwise)
    sections.npy                                      [N] (optional, one section)
    targets.npy                                       [N] bool (optional, all nodes)
    gene_names.txt                                    (optional, one per feature)
    class_names.txt                                   (optional, one per class)
    node_truth.npy / edge_truth.npy                    (optional rationale truth)
    noise_feature_indices.npy                         (optional diagnostic metadata)

The output directory contains the artifact plus a ``prototrim2_manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

MANIFEST_SCHEMA = "prototrim2.dataset_manifest.v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(output: Path, payload: dict[str, Any]) -> Path:
    target = output / "prototrim2_manifest.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def _prepare_output(output: Path, force: bool) -> None:
    if output.exists() and any(output.iterdir()) and not force:
        raise SystemExit(f"output directory {output} is not empty; pass --force to overwrite")
    output.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Graph classification
# ---------------------------------------------------------------------------


def _normalize_graphs(raw: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
    import torch
    from torch_geometric.data import Data

    class_names: dict[str, str] = {}
    if isinstance(raw, dict):
        class_names = {str(k): str(v) for k, v in (raw.get("class_names") or {}).items()}
        raw = raw.get("graphs")
    if isinstance(raw, Data):
        raw = [raw]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise SystemExit("graph input must contain a non-empty Data list")

    graphs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, data in enumerate(raw):
        if not isinstance(data, Data):
            raise SystemExit(f"graph {index} is {type(data).__name__}, expected Data")
        graph_id = str(getattr(data, "graph_id", "") or f"graph_{index:05d}")
        if graph_id in seen:
            raise SystemExit(f"duplicate graph_id {graph_id!r}")
        seen.add(graph_id)
        if data.x is None or data.edge_index is None or getattr(data, "y", None) is None:
            raise SystemExit(f"graph {graph_id!r} requires x, edge_index and y")
        x = torch.as_tensor(data.x).float().clone()
        edge_index = torch.as_tensor(data.edge_index).long().clone()
        if x.dim() != 2 or not bool(torch.isfinite(x).all()):
            raise SystemExit(f"graph {graph_id!r} x must be a finite [N, F] matrix")
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise SystemExit(f"graph {graph_id!r} edge_index must be [2, E]")
        if edge_index.numel() and (
            int(edge_index.min()) < 0 or int(edge_index.max()) >= int(x.size(0))
        ):
            raise SystemExit(f"graph {graph_id!r} edge_index is out of node range")
        record: dict[str, Any] = {
            "graph_id": graph_id,
            "x": x,
            "edge_index": edge_index,
            "y": int(torch.as_tensor(data.y).reshape(-1)[0]),
        }
        edge_attr = getattr(data, "edge_attr", None)
        if edge_attr is not None:
            record["edge_attr"] = torch.as_tensor(edge_attr).float().clone()
        for key in ("node_truth", "edge_truth"):
            value = getattr(data, key, None)
            if value is not None:
                record[key] = torch.as_tensor(value).bool()
        graphs.append(record)
    return graphs, class_names


def import_graph(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    source = Path(args.input)
    if not source.is_file():
        raise SystemExit(f"graph input not found: {source}")
    if not args.trusted:
        raise SystemExit(
            "refusing to unpickle PyG objects: pass --trusted only for files you trust"
        )
    raw = torch.load(source, map_location="cpu", weights_only=False)
    graphs, class_names = _normalize_graphs(raw)
    num_classes = max(
        int(graph["y"]) for graph in graphs
    ) + 1
    output = Path(args.output)
    _prepare_output(output, args.force)
    artifact = output / "dataset.pt"
    payload = {
        "schema_version": "prototrim2.custom_graph.v1",
        "task": "graph_classification",
        "num_classes": int(num_classes),
        "class_names": class_names,
        "graphs": graphs,
    }
    torch.save(payload, artifact)
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "dataset": output.name,
        "task": "graph_classification",
        "source_kind": "trusted_pyg_pt",
        "source_name": source.name,
        "source_sha256": _sha256_file(source),
        "artifact": artifact.name,
        "artifact_sha256": _sha256_file(artifact),
        "num_examples": len(graphs),
        "num_classes": int(num_classes),
        "input_dim": int(graphs[0]["x"].size(1)),
        "edge_dim": (
            None if "edge_attr" not in graphs[0] else int(graphs[0]["edge_attr"].size(1))
        ),
        "class_names": class_names,
        "has_rationale_truth": any(
            "node_truth" in graph or "edge_truth" in graph for graph in graphs
        ),
        "preparation": {
            "command": "scripts/import_data.py graph",
            "trusted_unpickle": True,
        },
    }
    _write_manifest(output, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Spatial node classification
# ---------------------------------------------------------------------------


def _load_array(directory: Path, name: str, *, keys: tuple[str, ...] = ()) -> np.ndarray | None:
    npy = directory / f"{name}.npy"
    if npy.is_file():
        return np.load(npy, allow_pickle=False)
    npz = directory / f"{name}.npz"
    if npz.is_file():
        with np.load(npz, allow_pickle=False) as arrays:
            for key in keys or (name,):
                if key in arrays:
                    return arrays[key]
            raise SystemExit(f"{npz} has none of the expected keys {keys or (name,)}")
    return None


def _read_lines(path: Path) -> list[str] | None:
    if not path.is_file():
        return None
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _knn_edge_index(
    coordinates: np.ndarray, sections: np.ndarray, k: int
) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors

    edges: set[tuple[int, int]] = set()
    for section in sorted(set(sections.tolist())):
        nodes = np.nonzero(sections == section)[0]
        if nodes.size < 2:
            continue
        neighbours = min(int(k), int(nodes.size) - 1)
        model = NearestNeighbors(n_neighbors=neighbours + 1).fit(coordinates[nodes])
        _, indices = model.kneighbors(coordinates[nodes])
        for row, targets in enumerate(indices[:, 1:]):
            for column in targets:
                left, right = int(nodes[row]), int(nodes[column])
                edges.add((min(left, right), max(left, right)))
    if not edges:
        return np.zeros((2, 0), dtype=np.int64)
    pairs = np.asarray(sorted(edges), dtype=np.int64)
    return np.concatenate([pairs.T, pairs[:, ::-1].T], axis=1)


def import_spatial(args: argparse.Namespace) -> dict[str, Any]:
    source = Path(args.input)
    if not source.is_dir():
        raise SystemExit(f"spatial input directory not found: {source}")
    features = _load_array(source, "features", keys=("features", "x"))
    coordinates = _load_array(source, "coordinates")
    labels = _load_array(source, "labels", keys=("labels", "y"))
    if features is None or labels is None:
        raise SystemExit("spatial input needs features and labels arrays")
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    num_nodes = features.shape[0]
    if features.ndim != 2 or num_nodes == 0:
        raise SystemExit("features must be a non-empty [N, F] array")
    if not np.isfinite(features).all():
        raise SystemExit("features contain non-finite values")
    if labels.shape != (num_nodes,):
        raise SystemExit("labels must have one entry per node")
    if int(labels.min()) < 0:
        raise SystemExit("labels must be non-negative class indices")

    if coordinates is not None:
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if coordinates.shape != (num_nodes, 2):
            raise SystemExit("coordinates must be [N, 2]")
        if not np.isfinite(coordinates).all():
            raise SystemExit("coordinates contain non-finite values")
    edge_index = _load_array(source, "edge_index")
    if edge_index is None:
        if coordinates is None:
            raise SystemExit("provide edge_index.npy or coordinates.npy for kNN connectivity")
        edge_index = _knn_edge_index(coordinates, np.zeros(num_nodes, dtype=np.int64), args.knn)
    edge_index = np.asarray(edge_index, dtype=np.int64)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise SystemExit("edge_index must be [2, E]")
    if edge_index.size and (
        int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes
    ):
        raise SystemExit("edge_index contains an out-of-range node index")

    sections = _load_array(source, "sections")
    sections = (
        np.zeros(num_nodes, dtype=np.int64)
        if sections is None
        else np.asarray(sections, dtype=np.int64).reshape(-1)
    )
    if sections.shape != (num_nodes,):
        raise SystemExit("sections must have one entry per node")
    targets = _load_array(source, "targets")
    targets = (
        np.ones(num_nodes, dtype=bool)
        if targets is None
        else np.asarray(targets, dtype=bool).reshape(-1)
    )
    if targets.shape != (num_nodes,):
        raise SystemExit("targets must be [N]")
    if not targets.any():
        raise SystemExit("targets selects no nodes")

    arrays: dict[str, np.ndarray] = {
        "schema_version": np.asarray("prototrim2.custom_spatial.v1"),
        "features": features,
        "edge_index": edge_index,
        "labels": labels,
        "sections": sections,
        "targets": targets,
    }
    if coordinates is not None:
        arrays["coordinates"] = coordinates
    for name in ("node_truth", "edge_truth"):
        value = _load_array(source, name)
        if value is not None:
            arrays[name] = np.asarray(value, dtype=bool).reshape(-1)
    noise = _load_array(source, "noise_feature_indices")
    if noise is not None:
        arrays["noise_feature_indices"] = np.asarray(noise, dtype=np.int64).reshape(-1)
    gene_names = _read_lines(source / "gene_names.txt")
    if gene_names is not None:
        if len(gene_names) != features.shape[1]:
            raise SystemExit("gene_names.txt must have one name per feature")
        arrays["gene_names"] = np.asarray(gene_names, dtype=str)
    class_names = _read_lines(source / "class_names.txt")
    if class_names is not None:
        if len(class_names) < int(labels.max()) + 1:
            raise SystemExit("class_names.txt must name every class")
        arrays["class_names"] = np.asarray(class_names, dtype=str)

    output = Path(args.output)
    _prepare_output(output, args.force)
    artifact = output / "dataset.npz"
    np.savez_compressed(artifact, **arrays)
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "dataset": output.name,
        "task": "node_classification",
        "source_kind": "portable_spatial_arrays",
        "source_name": source.name,
        "artifact": artifact.name,
        "artifact_sha256": _sha256_file(artifact),
        "num_nodes": int(num_nodes),
        "num_sections": int(len(set(sections.tolist()))),
        "num_targets": int(targets.sum()),
        "num_classes": int(labels.max()) + 1,
        "input_dim": int(features.shape[1]),
        "edge_dim": None,
        "num_edges": int(edge_index.shape[1]),
        "has_coordinates": coordinates is not None,
        "has_rationale_truth": "node_truth" in arrays or "edge_truth" in arrays,
        "gene_names": gene_names,
        "class_names": class_names,
        "preparation": {
            "command": "scripts/import_data.py spatial",
            "knn": None if coordinates is None or (source / "edge_index.npy").is_file() else args.knn,
            "ego_graphs_built_at_load": True,
        },
    }
    _write_manifest(output, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    graph = commands.add_parser("graph", help="Import a trusted PyG graph dataset")
    graph.add_argument("--input", required=True, help=".pt file with PyG Data objects")
    graph.add_argument("--output", required=True, help="Output dataset directory")
    graph.add_argument(
        "--trusted",
        action="store_true",
        help="Acknowledge that unpickling the input executes code",
    )
    graph.add_argument("--force", action="store_true", help="Overwrite a non-empty output")
    graph.set_defaults(handler=import_graph)

    spatial = commands.add_parser("spatial", help="Import spatial node-classification arrays")
    spatial.add_argument("--input", required=True, help="Directory of .npy/.npz/.txt arrays")
    spatial.add_argument("--output", required=True, help="Output dataset directory")
    spatial.add_argument(
        "--knn", type=int, default=6, help="Neighbours per node when edge_index is absent"
    )
    spatial.add_argument("--force", action="store_true", help="Overwrite a non-empty output")
    spatial.set_defaults(handler=import_spatial)

    args = parser.parse_args(argv)
    if getattr(args, "knn", 1) < 1:
        parser.error("--knn must be >= 1")
    manifest = args.handler(args)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
