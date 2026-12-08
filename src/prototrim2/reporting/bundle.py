"""Versioned, self-contained ProtoTRIM2 example bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

BUNDLE_SCHEMA_VERSION = "prototrim2.example.v2"
ROLE_NAMES = ("instance", "winning", "counterfactual")
REQUIRED_ARRAY_SUFFIXES = (
    "x",
    "edge_index",
    "edge_probs",
    "implied_node_probs",
    "hard_edge_mask",
    "hard_node_mask",
    "layout",
)

#: Recognised but optional per-role arrays.
OPTIONAL_ARRAY_SUFFIXES = (
    "edge_attr",
    "target_node_index",
    "node_truth",
    "edge_truth",
    "node_domain",
    "global_node_ids",
)

#: Four distinguishable states of a hard rationale panel.
#:
#: ``nonempty``   the role is masked and retained at least one edge
#: ``target_only`` the role is masked and retained ZERO edges; for a node task
#:                 this is a valid explanation, because h_t stays defined
#:                 through the target's own ungated self term
#: ``role_full``   the role is NOT masked in the active state (F); the whole
#:                 graph was used and there is no hard rationale to show
#: ``unavailable`` the panel could not be produced
RATIONALE_STATUSES = ("nonempty", "target_only", "role_full", "unavailable")

REQUIRED_RATIONALE_KEYS = (
    "status",
    "hard_edge_count",
    "total_edge_count",
    "target_isolated",
)


def _unique_edges(edge_index: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    edges = np.asarray(edge_index, dtype=np.int64)
    if edges.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    pairs: list[tuple[int, int]] = []
    arc_uid = np.empty(edges.shape[1], dtype=np.int64)
    index: dict[tuple[int, int], int] = {}
    for position, (source, target) in enumerate(edges.T.tolist()):
        pair = (min(int(source), int(target)), max(int(source), int(target)))
        uid = index.get(pair)
        if uid is None:
            uid = len(pairs)
            index[pair] = uid
            pairs.append(pair)
        arc_uid[position] = uid
    return pairs, arc_uid


def implied_node_probabilities(
    edge_index: np.ndarray,
    edge_probs: np.ndarray,
    num_nodes: int | None = None,
) -> np.ndarray:
    """Return ``q_v = 1 - product_e(1-p_e)`` over unique incident edges."""
    edges = np.asarray(edge_index, dtype=np.int64)
    probabilities = np.asarray(edge_probs, dtype=np.float64).reshape(-1)
    pairs, arc_uid = _unique_edges(edges)
    if probabilities.size == len(pairs):
        unique_probs = probabilities
    elif probabilities.size == edges.shape[1]:
        first_arc = np.asarray(
            [int(np.flatnonzero(arc_uid == uid)[0]) for uid in range(len(pairs))],
            dtype=np.int64,
        )
        unique_probs = probabilities[first_arc]
    else:
        raise ValueError("edge_probs must align with unique or directed edges")
    n = int(num_nodes if num_nodes is not None else (edges.max(initial=-1) + 1))
    product = np.ones(n, dtype=np.float64)
    for (source, target), probability in zip(pairs, unique_probs, strict=True):
        factor = 1.0 - float(probability)
        product[source] *= factor
        if target != source:
            product[target] *= factor
    return (1.0 - product).astype(np.float32)


def extract_hard_rationale_subgraph(
    x: np.ndarray,
    edge_index: np.ndarray,
    hard_edge_mask: np.ndarray,
    edge_attr: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extract exactly the selected-edge subgraph without restoring edges."""
    features = np.asarray(x)
    edges = np.asarray(edge_index, dtype=np.int64)
    hard = np.asarray(hard_edge_mask, dtype=bool).reshape(-1)
    pairs, arc_uid = _unique_edges(edges)
    if hard.size != edges.shape[1]:
        raise ValueError("hard_edge_mask must align with directed edge_index")
    selected_uids = {
        int(uid) for uid, selected in zip(arc_uid, hard, strict=True) if bool(selected)
    }
    selected_arcs = np.asarray(
        [index for index, uid in enumerate(arc_uid) if int(uid) in selected_uids],
        dtype=np.int64,
    )
    endpoints = np.unique(edges[:, selected_arcs]) if selected_arcs.size else np.empty(0, dtype=np.int64)
    remap = {int(old): new for new, old in enumerate(endpoints.tolist())}
    selected_edges = edges[:, selected_arcs].copy() if selected_arcs.size else np.empty((2, 0), dtype=np.int64)
    for row in range(2):
        selected_edges[row] = np.asarray([remap[int(value)] for value in selected_edges[row]], dtype=np.int64)
    result = {
        "x": features[endpoints],
        "edge_index": selected_edges,
        "node_indices": endpoints,
        "arc_indices": selected_arcs,
    }
    if edge_attr is not None:
        result["edge_attr"] = np.asarray(edge_attr)[selected_arcs]
    return result


def unique_undirected_count(edge_index: np.ndarray, mask: np.ndarray | None = None) -> int:
    """Count unique undirected edges, optionally restricted to a mask.

    Both stored arcs of one undirected edge count once.  This is the quantity
    the model masks over, so it is the only honest edge count for a figure.
    """
    edges = np.asarray(edge_index, dtype=np.int64)
    if mask is None:
        selected = range(edges.shape[1])
    else:
        flags = np.asarray(mask, dtype=bool).reshape(-1)
        if flags.size != edges.shape[1]:
            raise ValueError("mask must align with directed edge_index")
        selected = (index for index in range(edges.shape[1]) if flags[index])
    pairs = {
        (min(int(edges[0, i]), int(edges[1, i])), max(int(edges[0, i]), int(edges[1, i])))
        for i in selected
    }
    return len(pairs)


def validate_example_bundle(meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    if meta.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise ValueError(f"unsupported example schema: {meta.get('schema_version')!r}")
    for role in ROLE_NAMES:
        role_meta = meta.get("roles", {}).get(role, {})
        available = role == "instance" or role_meta.get("status", "available") != "unavailable"
        if not available:
            continue
        missing = [f"{role}_{suffix}" for suffix in REQUIRED_ARRAY_SUFFIXES if f"{role}_{suffix}" not in arrays]
        if missing:
            raise ValueError(f"bundle missing arrays: {', '.join(missing)}")
        edge_index = np.asarray(arrays[f"{role}_edge_index"])
        x = np.asarray(arrays[f"{role}_x"])
        if edge_index.shape[0] != 2 or x.ndim != 2:
            raise ValueError(f"invalid graph shapes for role {role}")
        edge_count = edge_index.shape[1]
        node_count = x.shape[0]
        for name in (f"{role}_edge_probs", f"{role}_hard_edge_mask"):
            if np.asarray(arrays[name]).reshape(-1).size != edge_count:
                raise ValueError(f"{name} does not align with edge_index")
        for name in (f"{role}_implied_node_probs", f"{role}_hard_node_mask"):
            if np.asarray(arrays[name]).reshape(-1).size != node_count:
                raise ValueError(f"{name} does not align with x")
        if np.asarray(arrays[f"{role}_layout"]).shape != (node_count, 2):
            raise ValueError(f"{role}_layout must have shape [N, 2]")
        for name in (f"{role}_node_domain", f"{role}_global_node_ids"):
            if name in arrays and np.asarray(arrays[name]).reshape(-1).size != node_count:
                raise ValueError(f"{name} does not align with x")
        if (
            f"{role}_node_truth" in arrays
            and np.asarray(arrays[f"{role}_node_truth"]).reshape(-1).size != node_count
        ):
            raise ValueError(f"{role}_node_truth does not align with x")
        if (
            f"{role}_edge_truth" in arrays
            and np.asarray(arrays[f"{role}_edge_truth"]).reshape(-1).size != edge_count
        ):
            raise ValueError(f"{role}_edge_truth does not align with directed edge_index")
        _validate_rationale(role, role_meta, arrays)


def _validate_rationale(
    role: str, role_meta: dict[str, Any], arrays: dict[str, np.ndarray]
) -> None:
    """The rationale block must prove which of the four states is rendered.

    ``hard_edge_count`` is cross-checked against the persisted deterministic
    mask so a figure can never claim an edge count the model did not produce.
    """
    rationale = role_meta.get("rationale")
    if not isinstance(rationale, dict):
        raise ValueError(f"role {role} is missing its rationale status block")
    missing = [key for key in REQUIRED_RATIONALE_KEYS if key not in rationale]
    if missing:
        raise ValueError(f"role {role} rationale is missing {', '.join(missing)}")
    if rationale["status"] not in RATIONALE_STATUSES:
        raise ValueError(
            f"role {role} rationale status {rationale['status']!r} is not one of "
            f"{RATIONALE_STATUSES}"
        )
    edge_index = arrays[f"{role}_edge_index"]
    observed = unique_undirected_count(edge_index, arrays[f"{role}_hard_edge_mask"])
    if int(rationale["hard_edge_count"]) != observed:
        raise ValueError(
            f"role {role} declares hard_edge_count={rationale['hard_edge_count']} "
            f"but the persisted hard mask retains {observed} unique edges"
        )
    total = unique_undirected_count(edge_index)
    if int(rationale["total_edge_count"]) != total:
        raise ValueError(
            f"role {role} declares total_edge_count={rationale['total_edge_count']} "
            f"but the graph has {total} unique edges"
        )
    if rationale["status"] == "nonempty" and observed == 0:
        raise ValueError(f"role {role} claims a nonempty rationale with zero edges")
    if rationale["status"] == "target_only" and observed != 0:
        raise ValueError(
            f"role {role} claims target-only but retains {observed} edges"
        )


def load_example_bundle(json_path: str | Path, npz_path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    with np.load(Path(npz_path), allow_pickle=False) as loaded:
        arrays = {key: loaded[key].copy() for key in loaded.files}
    validate_example_bundle(meta, arrays)
    return meta, arrays


def write_example_bundle(
    json_path: str | Path,
    npz_path: str | Path,
    meta: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> None:
    validate_example_bundle(meta, arrays)
    json_target = Path(json_path)
    npz_target = Path(npz_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    npz_target.parent.mkdir(parents=True, exist_ok=True)
    json_tmp = json_target.with_suffix(json_target.suffix + ".tmp")
    npz_tmp = npz_target.with_suffix(npz_target.suffix + ".tmp")
    json_tmp.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    with npz_tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    json_tmp.replace(json_target)
    npz_tmp.replace(npz_target)
