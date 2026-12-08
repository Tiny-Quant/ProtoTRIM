"""Dataset-neutral ProtoTRIM2 reporting export orchestration."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch

from .bundle import (
    BUNDLE_SCHEMA_VERSION,
    implied_node_probabilities,
    unique_undirected_count,
    write_example_bundle,
)
from .coverage import select_coverage_examples
from .manifest import build_reporting_manifest, write_reporting_manifest
from .render import render_from_bundle
from .selection import select_prototype_panels, select_report_examples, write_selection
from .spatial import build_slide_table, render_slide_overview, write_slide_nodes


def _layout(edge_index: np.ndarray, nodes: int) -> np.ndarray:
    graph = nx.Graph()
    graph.add_nodes_from(range(nodes))
    graph.add_edges_from(
        {
            (min(int(u), int(v)), max(int(u), int(v)))
            for u, v in edge_index.T.tolist()
            if int(u) != int(v)
        }
    )
    positions = nx.kamada_kawai_layout(graph, weight=None, scale=1.8)
    return np.asarray([positions[index] for index in range(nodes)], dtype=np.float64)


def _role_arrays(
    data: Any,
    role_record: Any,
    coordinates: dict[str, np.ndarray] | None = None,
    node_domains: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Figure arrays for one role, built from the CANONICAL RECORD.

    Reporting is a consumer: it expands the stored unique-edge probabilities
    and hard decisions onto directed arcs via the stored ``arc_uid`` map.  It
    never re-runs the model, re-derives a mask or chooses a threshold.
    """
    edge_index = data.edge_index.detach().cpu().numpy().astype(np.int64)
    x = data.x.detach().cpu().numpy().astype(np.float32)
    active = bool(role_record is not None and role_record.structural_active)
    if active and role_record.arc_uid is not None:
        arc_uids = np.asarray(role_record.arc_uid, dtype=np.int64)
        edge_probs = np.asarray(role_record.edge_probabilities)[arc_uids].astype(np.float32)
        hard_edges = np.asarray(role_record.edge_hard, dtype=bool)[arc_uids]
    else:
        edge_probs = np.ones(edge_index.shape[1], dtype=np.float32)
        hard_edges = np.zeros(edge_index.shape[1], dtype=bool)
    hard_nodes = np.zeros(x.shape[0], dtype=bool)
    for (source, target), selected in zip(edge_index.T.tolist(), hard_edges.tolist(), strict=True):
        if selected:
            hard_nodes[int(source)] = True
            hard_nodes[int(target)] = True
    arrays = {
        "x": x,
        "edge_index": edge_index,
        "edge_probs": edge_probs,
        "implied_node_probs": implied_node_probabilities(edge_index, edge_probs, x.shape[0]),
        "hard_edge_mask": hard_edges,
        "hard_node_mask": hard_nodes,
        "layout": _resolve_layout(data, edge_index, x.shape[0], coordinates),
    }
    if getattr(data, "edge_attr", None) is not None:
        arrays["edge_attr"] = data.edge_attr.detach().cpu().numpy().astype(np.float32)
    target = getattr(data, "target_node_index", None)
    if target is not None:
        arrays["target_node_index"] = target.detach().cpu().numpy().reshape(-1).astype(np.int64)
    global_ids = getattr(data, "global_node_ids", None)
    if global_ids is not None:
        arrays["global_node_ids"] = global_ids.detach().cpu().numpy().reshape(-1).astype(np.int64)
    if node_domains is not None:
        graph_id = str(getattr(data, "graph_id", ""))
        domains = node_domains.get(graph_id)
        if domains is not None and len(domains) == x.shape[0]:
            arrays["node_domain"] = np.asarray(domains, dtype=np.int64)
    return arrays


def _rationale_status(
    arrays: dict[str, np.ndarray],
    prefix: str,
    role_record: Any,
    *,
    is_node_task: bool,
) -> dict[str, Any]:
    """Classify the panel into one of the four distinguishable states.

    A missing cyan overlay is ambiguous without this block: it can mean the
    role was never masked, or that masking legitimately retained zero edges
    around a protected target, or that the panel failed.  The renderer reads
    ``status`` and never has to guess from an empty array.
    """
    edge_index = arrays[f"{prefix}_edge_index"]
    hard_mask = arrays[f"{prefix}_hard_edge_mask"]
    hard_count = unique_undirected_count(edge_index, hard_mask)
    total_count = unique_undirected_count(edge_index)
    truth_mask = arrays.get(f"{prefix}_edge_truth")
    gt_count = unique_undirected_count(edge_index, truth_mask) if truth_mask is not None else None
    overlap = None
    if truth_mask is not None:
        both = np.asarray(hard_mask, dtype=bool) & np.asarray(truth_mask, dtype=bool)
        overlap = unique_undirected_count(edge_index, both)

    target_array = arrays.get(f"{prefix}_target_node_index")
    target_index = None
    if target_array is not None and np.asarray(target_array).size:
        target_index = int(np.asarray(target_array).reshape(-1)[0])

    target_isolated = False
    if target_index is not None:
        incident = [
            position
            for position, (u, v) in enumerate(np.asarray(edge_index).T.tolist())
            if int(u) == target_index or int(v) == target_index
        ]
        target_isolated = not any(bool(np.asarray(hard_mask)[i]) for i in incident)

    structural_active = bool(role_record is not None and role_record.structural_active)
    if not structural_active:
        status = "role_full"
        reason = "this role is not masked in the active state; the full graph was used"
    elif hard_count > 0:
        status, reason = "nonempty", None
    elif is_node_task and target_index is not None:
        status = "target_only"
        reason = "the rationale is the protected target with zero retained edges"
    else:
        status = "target_only" if target_index is not None else "unavailable"
        reason = (
            "the rationale retained zero edges"
            if target_index is not None
            else "the mask retained zero edges and there is no target anchor"
        )
    return {
        "status": status,
        "reason": reason,
        "hard_edge_count": int(hard_count),
        "total_edge_count": int(total_count),
        "gt_edge_count": gt_count,
        "hard_gt_overlap_count": overlap,
        "target_isolated": bool(target_isolated),
        "target_node_index": target_index,
    }


def _resolve_layout(
    data: Any,
    edge_index: np.ndarray,
    nodes: int,
    coordinates: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Prefer real spatial coordinates; fall back to a graph layout."""
    if coordinates is not None:
        graph_id = str(getattr(data, "graph_id", ""))
        positions = coordinates.get(graph_id)
        if positions is not None and positions.shape[0] == nodes:
            return np.asarray(positions, dtype=np.float64)
    return _layout(edge_index, nodes)


def _safe_id(graph_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(graph_id))


def _parent_metadata(
    info: dict[str, Any],
    slots: list[dict[str, Any]],
    example_metadata: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    """Ground-truth metadata of the REAL prototype parent behind a panel.

    Prototype parents are themselves training examples, so their niche and
    orientation already live in ``example_metadata`` keyed by graph id; no
    upstream schema change is needed.  The renderer never sees the dataset.
    """
    parent_id = str(info.get("parent_graph_id"))
    record = {
        "graph_id": parent_id,
        "slot_id": info.get("slot_id"),
        "class_index": info.get("class_index"),
        "slot_index": info.get("slot_index"),
    }
    slot_payload = next(
        (slot for slot in slots if str(slot.get("parent_graph_id")) == parent_id), None
    )
    if slot_payload is not None:
        record["source_graph_id"] = slot_payload.get("source_graph_id")
        record["target_node_id"] = slot_payload.get("target_node_id")
    extra = (example_metadata or {}).get(parent_id)
    if extra:
        for key in ("niche", "orientation", "domain", "target_node_id"):
            if key in extra:
                record[key] = extra[key]
    return record


def export_reporting_artifacts(
    run_dir: str | Path,
    model: Any,
    evaluated_examples: list[Any],
    *,
    dataset_name: str,
    bank: Any,
    stage_id: str,
    checkpoint_epoch: int,
    split_name: str,
    run_id: str,
    truth_provider: Callable[[Any], dict[str, Any]] | None = None,
    coordinates: dict[str, np.ndarray] | None = None,
    example_metadata: dict[str, dict[str, Any]] | None = None,
    node_domains: dict[str, np.ndarray] | None = None,
    niches: tuple[str, ...] | None = None,
    slide: dict[str, Any] | None = None,
    run_records: Any = None,
    dataset_metadata: dict[str, Any] | None = None,
    selection_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export and render one deterministic, dataset-neutral reporting split.

    ``selection_plan`` (evidence best/worst entries) replaces coverage selection
    when given. Coverage is still computed and written for the record.
    """
    if not evaluated_examples:
        raise ValueError("reporting requires a non-empty evaluated split")
    for item in evaluated_examples:
        item.data.graph_id = item.graph_id

    # Reporting is a pure CONSUMER of the single deterministic test traversal.
    # It must never initiate another model evaluation (plan correction 3).
    if run_records is None:
        raise ValueError(
            "reporting requires the canonical RunRecords from the single test "
            "traversal; it must not re-run the model"
        )
    by_record = {record.graph_id: record for record in run_records.examples}
    missing = [item.graph_id for item in evaluated_examples if item.graph_id not in by_record]
    if missing:
        raise ValueError(f"reporting examples absent from the evaluation records: {missing[:3]}")
    ordered = [by_record[item.graph_id] for item in evaluated_examples]

    probabilities = torch.as_tensor(np.stack([r.probabilities for r in ordered]))
    scores = torch.as_tensor(np.stack([r.class_scores for r in ordered]))
    similarities = torch.as_tensor(np.stack([r.similarities for r in ordered]))
    weights = torch.as_tensor(np.stack([r.weights for r in ordered]))
    contributions = torch.as_tensor(np.stack([r.attribution for r in ordered]))
    labels = torch.as_tensor(np.asarray([r.true_label for r in ordered], dtype=np.int64))
    slots = (
        model.get_bank_payload().get("slots", [])
        if hasattr(model, "get_bank_payload")
        else bank.get("slots", [])
    )
    prototype_by_index = list(run_records.prototypes)

    records = []
    for index, item in enumerate(evaluated_examples):
        true_label = int(labels[index])
        predicted = int(probabilities[index].argmax())
        other = scores[index].clone()
        other[true_label] = float("-inf")
        records.append(
            {
                "index": index,
                "graph_id": item.graph_id,
                "true_label": true_label,
                "predicted_label": predicted,
                "correct": predicted == true_label,
                "confidence": float(probabilities[index, predicted]),
                "true_class_margin": float(scores[index, true_label] - other.max()),
                "niche": (example_metadata or {}).get(item.graph_id, {}).get("niche"),
            }
        )
    cells, coverage = select_coverage_examples(records, niches=niches)
    secondary = select_report_examples(records)

    chosen: dict[str, list[str]] = {}
    for cell in cells:
        if cell["status"] == "available":
            label = f"class{cell['class']}"
            if cell["niche"] is not None:
                label += f"/{cell['niche']}"
            label += "/correct" if cell["correct"] else "/incorrect"
            chosen.setdefault(str(cell["graph_id"]), []).append(label)
    for entry in secondary:
        if entry["status"] == "available":
            chosen.setdefault(str(entry["graph_id"]), []).append(str(entry["role"]))

    flattened_plan: list[dict[str, Any]] | None = None
    if selection_plan is not None:
        chosen = {}
        flattened_plan = []
        for entry in selection_plan["entries"]:
            if entry.get("status") != "available":
                continue
            chosen.setdefault(str(entry["graph_id"]), []).append(str(entry["label"]))
            flattened_plan.append(
                {"graph_id": str(entry["graph_id"]), "role": str(entry["label"])}
            )

    root = Path(run_dir)
    examples_dir = root / "extras" / "examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    reports: dict[str, dict[str, Any]] = {}

    def _attach_paths(entry: dict[str, Any]) -> None:
        if entry.get("status") != "available" or not entry.get("graph_id"):
            return
        safe = _safe_id(str(entry["graph_id"]))
        entry["bundle_json"] = f"extras/examples/example_{safe}.json"
        entry["bundle_npz"] = f"extras/examples/example_{safe}.npz"
        entry["figure"] = f"example_{safe}.png"

    for entry in cells:
        _attach_paths(entry)
    for entry in secondary:
        _attach_paths(entry)

    flattened = [entry for entry in (*cells, *secondary) if entry.get("status") == "available"]
    if flattened_plan is not None:
        flattened = flattened_plan
    write_selection(
        examples_dir / "selection.json",
        {
            "schema_version": "prototrim2.selection.v2",
            "run_id": run_id,
            "dataset": dataset_name,
            "split": split_name,
            "evaluated_stage": stage_id,
            "checkpoint": {"epoch": checkpoint_epoch, "rule": "per_stage_best"},
            "primary": coverage,
            "secondary": {"kind": "best_correct_worst_margin", "selections": secondary},
            # Flattened view retained so existing consumers keep working.
            "selections": flattened,
            "evidence_plan": selection_plan,
        },
    )
    write_selection(examples_dir / "coverage.json", coverage)
    reports["selection"] = {
        "status": "available",
        "path": "extras/examples/selection.json",
        "reason": None,
    }
    reports["example_coverage"] = {
        "status": "available",
        "path": "extras/examples/coverage.json",
        "reason": None,
    }
    by_id = {item.graph_id: item for item in evaluated_examples}
    prototype_data = [slot.parent for slot in model.bank.slots]
    is_node_task = bool(getattr(model, "is_node_task", False))

    for graph_id, roles in sorted(chosen.items()):
        index = next(record["index"] for record in records if record["graph_id"] == graph_id)
        record = records[index]
        winning, counterfactual = select_prototype_panels(
            scores[index].tolist(),
            contributions[index].tolist(),
            similarities[index].tolist(),
            # Records always store the per-example weight view [C, K].
            weights[index].tolist(),
            slots,
        )
        arrays: dict[str, np.ndarray] = {}
        role_records_by_prefix: dict[str, Any] = {}
        instance_data = by_id[graph_id].data
        role_records_by_prefix["instance"] = ordered[index].instance
        for key, value in _role_arrays(
            instance_data, ordered[index].instance, coordinates, node_domains
        ).items():
            arrays[f"instance_{key}"] = value
        instance_truth = truth_provider(instance_data) if truth_provider is not None else None
        roles_meta = {}
        for prefix, info in (("winning", winning), ("counterfactual", counterfactual)):
            if info.get("status") == "unavailable":
                roles_meta[prefix] = {"status": "unavailable", "reason": info.get("reason")}
                continue
            slot_index = int(info["class_index"]) * model.k_per_class + int(info["slot_index"])
            prototype_parent = prototype_data[slot_index]
            prototype_record = (
                prototype_by_index[slot_index] if slot_index < len(prototype_by_index) else None
            )
            role_records_by_prefix[prefix] = (
                prototype_record.rationale if prototype_record is not None else None
            )
            for key, value in _role_arrays(
                prototype_parent,
                prototype_record.rationale if prototype_record is not None else None,
                coordinates,
                node_domains,
            ).items():
                arrays[f"{prefix}_{key}"] = value
            truth = truth_provider(prototype_parent) if truth_provider is not None else None
            roles_meta[prefix] = {
                "status": "available",
                "ground_truth": {
                    "status": "unavailable",
                    "reason": f"{dataset_name} ground truth is not supplied",
                },
                "parent": _parent_metadata(info, slots, example_metadata),
            }
            if truth is not None:
                if truth.get("node_truth") is not None:
                    arrays[f"{prefix}_node_truth"] = np.asarray(truth["node_truth"], dtype=bool)
                if truth.get("edge_truth") is not None:
                    arrays[f"{prefix}_edge_truth"] = np.asarray(truth["edge_truth"], dtype=bool)
                roles_meta[prefix]["ground_truth"] = {"status": "available", "reason": None}
        roles_meta["instance"] = {
            "status": "available",
            "ground_truth": {
                "status": "unavailable",
                "reason": f"{dataset_name} ground truth is not supplied",
            },
            "parent": None,
        }
        if instance_truth is not None:
            if instance_truth.get("node_truth") is not None:
                arrays["instance_node_truth"] = np.asarray(
                    instance_truth["node_truth"], dtype=bool
                )
            if instance_truth.get("edge_truth") is not None:
                arrays["instance_edge_truth"] = np.asarray(
                    instance_truth["edge_truth"], dtype=bool
                )
            roles_meta["instance"]["ground_truth"] = {"status": "available", "reason": None}
        for prefix in ("instance", "winning", "counterfactual"):
            if f"{prefix}_edge_probs" not in arrays:
                continue
            roles_meta[prefix]["expected_edge_retention"] = float(
                np.mean(arrays[f"{prefix}_edge_probs"])
            )
            roles_meta[prefix]["deterministic_edge_retention"] = float(
                np.mean(arrays[f"{prefix}_hard_edge_mask"])
            )
            roles_meta[prefix]["rationale"] = _rationale_status(
                arrays,
                prefix,
                role_records_by_prefix.get(prefix),
                is_node_task=is_node_task,
            )
        safe = _safe_id(graph_id)
        metadata = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "run_id": run_id,
            "dataset": dataset_name,
            "split": split_name,
            "graph_id": graph_id,
            "selection_roles": roles,
            "selection_reason": "; ".join(roles),
            "evaluated_stage": stage_id,
            "mode": {
                (False, False): "FF",
                (True, False): "MF",
                (False, True): "FM",
                (True, True): "MM",
            }[
                (
                    run_records.state[0] == "learned",
                    run_records.state[1] == "learned",
                )
            ],
            "checkpoint": {
                "rule": "per_stage_best",
                "epoch": checkpoint_epoch,
                "source": "checkpoint.pt",
            },
            "true_label": record["true_label"],
            "predicted_label": record["predicted_label"],
            "correct": record["correct"],
            "confidence": record["confidence"],
            "true_class_margin": record["true_class_margin"],
            "class_probabilities": probabilities[index].tolist(),
            "class_names": (dataset_metadata or {}).get("class_names"),
            "truth_provenance": (dataset_metadata or {}).get("truth_provenance"),
            "class_scores": scores[index].tolist(),
            "similarities": similarities[index].tolist(),
            # Aggregators whose weights depend on the example (mean, and any
            # aggregator under exclusion) return [B, C, K]; shared weights are
            # [C, K].  Serialize the per-example view either way.
            "weights": weights[index].tolist(),
            "contributions": contributions[index].tolist(),
            "winning": winning,
            "counterfactual": counterfactual,
            "roles": roles_meta,
            "truth": {key: value["ground_truth"] for key, value in roles_meta.items()},
        }
        if example_metadata is not None and graph_id in example_metadata:
            metadata["example_metadata"] = dict(example_metadata[graph_id])
        json_path = examples_dir / f"example_{safe}.json"
        npz_path = examples_dir / f"example_{safe}.npz"
        write_example_bundle(json_path, npz_path, metadata, arrays)
        reports[f"example_{safe}_bundle"] = {
            "status": "available",
            "json": f"extras/examples/{json_path.name}",
            "npz": f"extras/examples/{npz_path.name}",
            "reason": None,
        }
        figure_path = root / "figures" / f"example_{safe}.png"
        render_from_bundle(json_path, npz_path, figure_path)
        reports[f"example_{safe}_figure"] = {
            "status": "available",
            "path": f"figures/{figure_path.name}",
            "reason": None,
        }
    if slide is not None:
        table = build_slide_table(
            slide["global_nodes"],
            predictions=slide["predictions"],
            splits=slide["splits"],
            dataset=dataset_name,
            data_hash=slide.get("data_hash"),
        )
        write_slide_nodes(root / "extras" / "slide_nodes.json", table)
        reports["spatial_overview_data"] = {
            "status": "available",
            "path": "extras/slide_nodes.json",
            "reason": None,
        }
        render_slide_overview(
            table,
            root / "figures" / "slide_overview.png",
            num_classes=int(slide["num_classes"]),
            edges=slide["global_nodes"].get("edges"),
            title=f"{dataset_name} | whole-slide overview | run {run_id}",
        )
        reports["spatial_overview_figure"] = {
            "status": "available",
            "path": "figures/slide_overview.png",
            "reason": None,
        }
    else:
        reason = f"{dataset_name} does not supply whole-slide coordinates"
        reports["spatial_overview_data"] = {
            "status": "unavailable",
            "path": None,
            "reason": reason,
        }
        reports["spatial_overview_figure"] = {
            "status": "unavailable",
            "path": None,
            "reason": reason,
        }
    reports["ground_truth_overlay"] = (
        {"status": "available", "path": None, "reason": None}
        if truth_provider is not None
        else {
            "status": "unavailable",
            "path": None,
            "reason": f"{dataset_name} ground truth is not supplied by the current adapter",
        }
    )
    manifest = build_reporting_manifest(run_id, reports)
    write_reporting_manifest(root / "extras" / "reporting_manifest.json", manifest, root=root)
    return manifest
