"""Exact geometry-matched parent distance matrices and cache artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .selection import GraphCandidate
from .similarity import ComparisonView, Similarity
from .similarity.embedding import COSINE_EPS, task_readout

DISTANCE_CACHE_VERSION = "six_step_v1_parent_geometry_v1" 


@dataclass(frozen=True)
class DistanceMatrixResult:
    distances: np.ndarray
    class_metadata: dict[int, dict[str, Any]]
    cache_metadata: dict[str, Any]


def tensor_state_hash(module: torch.nn.Module) -> str:
    """Content hash over ordered state names, dtypes, shapes, and bytes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        cpu = tensor.detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(np.asarray(cpu.shape, dtype=np.int64).tobytes())
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def candidate_data_hash(candidate: GraphCandidate) -> str:
    """Content fingerprint for one rooted model example."""
    digest = hashlib.sha256(candidate.graph_id.encode("utf-8"))
    digest.update(str(int(candidate.label)).encode("ascii"))
    data = candidate.data
    for name in ("x", "edge_index", "edge_attr", "target_node_index"):
        value = getattr(data, name, None)
        if value is None:
            digest.update(f"{name}=none".encode("ascii"))
            continue
        tensor = value.detach().contiguous().cpu()
        digest.update(name.encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _view_at(view: ComparisonView, index: int) -> ComparisonView:
    take = slice(index, index + 1)
    return ComparisonView(
        node_embeddings=view.node_embeddings[take],
        node_validity=view.node_validity[take],
        node_mass=view.node_mass[take],
        root_index=None if view.root_index is None else view.root_index[take],
        structure=None if view.structure is None else view.structure[take],
    )


def _digest_metadata(metadata: dict[str, Any]) -> tuple[str, bytes]:
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest(), encoded


def _matrix_checksum(matrix: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(matrix, dtype=np.float64).tobytes()).hexdigest()


def _load_cache(path: Path, expected_key: str) -> tuple[np.ndarray, dict[str, Any]] | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as payload:
            matrix = np.asarray(payload["distances"], dtype=np.float64)
            metadata = json.loads(bytes(payload["metadata"].tolist()).decode("utf-8"))
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
    if metadata.get("cache_key") != expected_key:
        return None
    if metadata.get("matrix_sha256") != _matrix_checksum(matrix):
        return None
    if not np.isfinite(matrix).all():
        return None
    return matrix, metadata


def _write_cache(path: Path, matrix: np.ndarray, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":"), default=str).encode()
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            distances=np.asarray(matrix, dtype=np.float64),
            metadata=np.frombuffer(encoded, dtype=np.uint8),
        )
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _embedding_distance_matrix(
    views: Sequence[ComparisonView], similarity: Similarity, task: str
) -> np.ndarray:
    vectors = torch.cat([task_readout(view, task) for view in views], dim=0)
    if similarity.geometry == "cosine":
        unit = F.normalize(vectors, p=2, dim=-1, eps=COSINE_EPS)
        return (1.0 - unit @ unit.T).detach().cpu().double().numpy()
    if similarity.geometry == "sqeuclidean":
        norms = vectors.square().sum(dim=-1)
        distances = norms[:, None] + norms[None, :] - 2.0 * vectors @ vectors.T
        # Roundoff can make the algebraic squared distance a tiny negative.
        return distances.clamp_min(0.0).detach().cpu().double().numpy()
    raise ValueError(f"{similarity.geometry!r} is not a pooled vector geometry")


def _solver_distance_matrix(
    views: Sequence[ComparisonView], similarity: Similarity, pair_batch_size: int
) -> tuple[np.ndarray, dict[str, Any]]:
    count = len(views)
    symmetric = bool(getattr(similarity, "symmetric", False))
    matrix = np.zeros((count, count), dtype=np.float64)
    raw_diagonal = []
    solve_seconds = 0.0
    pair_solves = 0
    for view in views:
        started = time.perf_counter()
        diagonal = similarity.pair_distance(view, view)
        solve_seconds += time.perf_counter() - started
        raw_diagonal.append(float(diagonal.detach().cpu()))
        pair_solves += 1
    pairs = [
        (left, right)
        for left in range(count)
        for right in (range(left + 1, count) if symmetric else range(count))
        if left != right
    ]
    aligned = getattr(similarity, "aligned_pair_distances", None)
    if aligned is not None:
        buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for left, right in pairs:
            shape = (
                int(views[left].node_embeddings.size(1)),
                int(views[right].node_embeddings.size(1)),
            )
            buckets.setdefault(shape, []).append((left, right))
        iteration_counts: list[int] = []
        convergence_errors: list[float] = []
        for shape_pairs in buckets.values():
            for offset in range(0, len(shape_pairs), int(pair_batch_size)):
                pair_indices = shape_pairs[offset : offset + int(pair_batch_size)]
                left_views = [views[left] for left, _ in pair_indices]
                right_views = [views[right] for _, right in pair_indices]
                left_batch = ComparisonView(
                    node_embeddings=torch.cat([view.node_embeddings for view in left_views]),
                    node_validity=torch.cat([view.node_validity for view in left_views]),
                    node_mass=torch.cat([view.node_mass for view in left_views]),
                    root_index=(
                        None
                        if left_views[0].root_index is None
                        else torch.cat([view.root_index for view in left_views])
                    ),
                    structure=(
                        None
                        if left_views[0].structure is None
                        else torch.cat([view.structure for view in left_views])
                    ),
                )
                right_batch = ComparisonView(
                    node_embeddings=torch.cat([view.node_embeddings for view in right_views]),
                    node_validity=torch.cat([view.node_validity for view in right_views]),
                    node_mass=torch.cat([view.node_mass for view in right_views]),
                    root_index=(
                        None
                        if right_views[0].root_index is None
                        else torch.cat([view.root_index for view in right_views])
                    ),
                    structure=(
                        None
                        if right_views[0].structure is None
                        else torch.cat([view.structure for view in right_views])
                    ),
                )
                started = time.perf_counter()
                values, diagnostics = aligned(left_batch, right_batch)
                solve_seconds += time.perf_counter() - started
                values = values.detach().cpu().double().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("geometry returned a non-finite candidate distance")
                for (left, right), value in zip(pair_indices, values, strict=True):
                    matrix[left, right] = float(value)
                    if symmetric:
                        matrix[right, left] = float(value)
                pair_solves += len(pair_indices)
                iteration_counts.append(int(diagnostics["iterations"]))
                convergence_errors.append(float(diagnostics["marginal_error"]))
    else:
        for left, right in pairs:
            started = time.perf_counter()
            distance = similarity.pair_distance(views[left], views[right])
            solve_seconds += time.perf_counter() - started
            value = float(distance.detach().cpu())
            if not np.isfinite(value):
                raise ValueError("geometry returned a non-finite candidate distance")
            matrix[left, right] = value
            if symmetric:
                matrix[right, left] = value
            pair_solves += 1
        iteration_counts = []
        convergence_errors = []
    np.fill_diagonal(matrix, 0.0)
    return matrix, {
        "symmetric": symmetric,
        "raw_diagonal": raw_diagonal,
        "pair_solves": pair_solves,
        "unique_off_diagonal_solves": count * (count - 1) // 2
        if symmetric
        else count * (count - 1),
        "solve_seconds": solve_seconds,
        "iteration_counts": iteration_counts,
        "convergence_errors": convergence_errors,
    }


def build_parent_distance_matrix(
    candidates: Sequence[GraphCandidate],
    views_by_id: dict[str, ComparisonView],
    *,
    similarity: Similarity,
    task: str,
    cache_dir: str | Path | None = None,
    cache_context: dict[str, Any] | None = None,
    symmetry_atol: float = 1e-10,
    pair_batch_size: int = 64,
) -> DistanceMatrixResult:
    """Build a complete class-block matrix under the configured geometry.

    Cross-class entries are unused and left zero. Per-class cache artifacts are
    content-addressed by candidate order and all caller-supplied scientific
    context. The selector consumes only the returned IDs/classes/matrix.
    """
    if int(pair_batch_size) < 1:
        raise ValueError("pair_batch_size must be positive")
    ordered = sorted(candidates, key=lambda item: item.graph_id)
    ids = [item.graph_id for item in ordered]
    labels = [int(item.label) for item in ordered]
    if len(set(ids)) != len(ids):
        raise ValueError("candidate IDs must be unique for distance construction")
    missing = set(ids) - set(views_by_id)
    if missing:
        raise KeyError(f"missing full-context encodings for {sorted(missing)[:3]}")
    symmetric = bool(getattr(similarity, "symmetric", False))
    base_metadata = {
        "cache_version": DISTANCE_CACHE_VERSION,
        "dataset_identity": (cache_context or {}).get("dataset_identity"),
        "split_identity": (cache_context or {}).get("split_identity"),
        "context_encoder_state_hash": (cache_context or {}).get("context_encoder_state_hash"),
        "geometry": similarity.geometry,
        "geometry_parameters": (cache_context or {}).get("geometry_parameters", {}),
        "task_root_semantics": task,
        "structural_features": (cache_context or {}).get("structural_features", {}),
        "distance_implementation": DISTANCE_CACHE_VERSION,
        "symmetry": symmetric,
        "pair_batch_size": int(pair_batch_size),
        "dtype": "float64",
        "candidate_ids": ids,
        "candidate_data_sha256": {
            candidate.graph_id: candidate_data_hash(candidate) for candidate in ordered
        },
        "labels": labels,
        "selection_diagonal": "explicit_zero",
    }
    matrix = np.zeros((len(ids), len(ids)), dtype=np.float64)
    all_metadata: dict[int, dict[str, Any]] = {}
    cache_hits = cache_misses = 0
    total_pair_solves = 0
    total_geometry_seconds = 0.0
    total_cache_bytes = 0
    for label in sorted(set(labels)):
        positions = [index for index, value in enumerate(labels) if value == label]
        class_ids = [ids[index] for index in positions]
        class_metadata = {**base_metadata, "class": int(label), "candidate_ids": class_ids}
        cache_key, _ = _digest_metadata(class_metadata)
        path = None if cache_dir is None else Path(cache_dir) / cache_key / f"class_{label}.npz"
        cache_load_started = time.perf_counter()
        cached = None if path is None else _load_cache(path, cache_key)
        cache_load_seconds = time.perf_counter() - cache_load_started
        if cached is not None:
            class_matrix, artifact_metadata = cached
            artifact_metadata = {
                **artifact_metadata,
                "cache_hit": True,
                "cached_pair_solves": int(artifact_metadata.get("pair_solves", 0)),
                "creation_geometry_seconds": float(artifact_metadata.get("geometry_seconds", 0.0)),
                "geometry_seconds": 0.0,
                "cache_load_seconds": cache_load_seconds,
                "pair_solves": 0,
            }
            cache_hits += 1
        else:
            class_views = [views_by_id[graph_id] for graph_id in class_ids]
            started = time.perf_counter()
            if similarity.geometry in ("cosine", "sqeuclidean"):
                class_matrix = _embedding_distance_matrix(class_views, similarity, task)
                solve_info = {
                    "symmetric": True,
                    "raw_diagonal": np.diag(class_matrix).tolist(),
                    "pair_solves": 0,
                    "unique_off_diagonal_solves": 0,
                    "solve_seconds": 0.0,
                    "iteration_counts": [],
                    "convergence": [],
                }
                np.fill_diagonal(class_matrix, 0.0)
            else:
                class_matrix, solve_info = _solver_distance_matrix(
                    class_views, similarity, pair_batch_size
                )
            geometry_seconds = time.perf_counter() - started
            if not np.isfinite(class_matrix).all():
                raise ValueError(f"geometry produced non-finite distances for class {label}")
            if symmetric and not np.allclose(
                class_matrix, class_matrix.T, rtol=0, atol=symmetry_atol
            ):
                raise ValueError(
                    f"geometry {similarity.geometry!r} violated declared symmetry "
                    f"for class {label}"
                )
            artifact_metadata = {
                **class_metadata,
                **solve_info,
                "cache_key": cache_key,
                "geometry_seconds": geometry_seconds,
                "matrix_sha256": _matrix_checksum(class_matrix),
                "cache_hit": False,
            }
            if path is not None:
                _write_cache(path, class_matrix, artifact_metadata)
            cache_misses += 1
        if class_matrix.shape != (len(positions), len(positions)):
            raise ValueError(f"cached class matrix has invalid shape for class {label}")
        artifact_metadata = {
            **artifact_metadata,
            "cache_path": None if path is None else str(path),
            "cache_file_bytes": 0
            if path is None or not path.exists()
            else int(path.stat().st_size),
        }
        matrix[np.ix_(positions, positions)] = class_matrix
        all_metadata[int(label)] = artifact_metadata
        total_pair_solves += int(artifact_metadata.get("pair_solves", 0))
        total_geometry_seconds += float(artifact_metadata.get("geometry_seconds", 0.0))
        total_cache_bytes += int(artifact_metadata.get("cache_file_bytes", 0))
    return DistanceMatrixResult(
        distances=matrix,
        class_metadata=all_metadata,
        cache_metadata={
            **base_metadata,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "pair_solves": total_pair_solves,
            "geometry_seconds": total_geometry_seconds,
            "cache_file_bytes": total_cache_bytes,
            "matrix_sha256": _matrix_checksum(matrix),
        },
    )
