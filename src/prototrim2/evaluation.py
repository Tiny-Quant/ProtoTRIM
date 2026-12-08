"""Prediction and rationale evaluation for ProtoTRIM2 Phase 2."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import Tensor
from torch.nn import functional as F


def per_class_metrics(probabilities: Tensor, labels: Tensor, num_classes: int) -> dict[str, Any]:
    """Per-class precision, recall, F1 and support, plus the confusion matrix.

    Rows of ``confusion_matrix`` are true classes, columns are predicted
    classes, over the full label set ``0..num_classes-1``.
    """
    predictions = probabilities.argmax(dim=-1).cpu().numpy()
    truth = labels.cpu().numpy()
    classes = list(range(int(num_classes)))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=classes, zero_division=np.nan
    )
    return {
        "per_class_precision": [float(value) for value in precision],
        "per_class_recall": [float(value) for value in recall],
        "per_class_f1": [float(value) for value in f1],
        "per_class_support": [int(value) for value in support],
        "confusion_matrix": confusion_matrix(truth, predictions, labels=classes).tolist(),
    }


def prediction_metrics(
    probabilities: Tensor, labels: Tensor, num_classes: int
) -> dict[str, float]:
    """Compute accuracy, balanced accuracy, ROC-AUC, and CE."""
    predictions = probabilities.argmax(dim=-1).cpu().numpy()
    truth = labels.cpu().numpy()
    scores = probabilities.clamp_min(1e-12).log()

    ce = float(F.nll_loss(scores, labels).detach())
    accuracy = float(accuracy_score(truth, predictions))
    balanced = float(balanced_accuracy_score(truth, predictions))

    roc = float("nan")
    unique = np.unique(truth)
    if len(unique) >= 2:
        try:
            if num_classes == 2:
                roc = float(roc_auc_score(truth, probabilities[:, unique[1]].cpu().numpy()))
            else:
                roc = float(roc_auc_score(truth, probabilities.cpu().numpy(), multi_class="ovr"))
        except ValueError:
            roc = float("nan")

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "roc_auc": roc,
        "ce": ce,
    }


def _edge_retention(b: Tensor, valid_e: Tensor) -> Tensor:
    """Per-graph selected-edge fraction ``|E_R| / |E|``."""
    return (b * valid_e).sum(dim=-1) / valid_e.sum(dim=-1).clamp_min(1)


def feature_mask_diagnostics(mask_outputs: dict[str, Any]) -> dict[str, Any]:
    """Feature-rationale diagnostics, kept SEPARATE from structural ones.

    A retained edge says nothing about which input channels mattered, so the
    two rationale kinds are never mixed into one retention number.
    """
    diagnostics: dict[str, Any] = {}
    for role in ("instance", "prototype"):
        out = mask_outputs.get(role) or {}
        feature = out.get("feature")
        if feature is None:
            diagnostics[f"{role}_feature_rho_p"] = float("nan")
            diagnostics[f"{role}_feature_rho_det"] = float("nan")
            diagnostics[f"{role}_feature_retained"] = float("nan")
            continue
        diagnostics[f"{role}_feature_rho_p"] = float(feature.nonzero_probabilities.mean())
        diagnostics[f"{role}_feature_rho_det"] = float(
            feature.hard_deterministic_gates.to(feature.logits.dtype).mean()
        )
        diagnostics[f"{role}_feature_retained"] = float(feature.retained_fraction.mean())
    return diagnostics


def similarity_diagnostics(result: Any) -> dict[str, Any]:
    """Scalar means of the configured geometry's components and transport."""
    if result is None:
        return {}
    diagnostics: dict[str, Any] = {
        "similarity_geometry": getattr(result, "geometry", "unknown"),
        "similarity_distance_mean": float(result.distance.mean()),
        "similarity_score_mean": float(result.score.mean()),
    }
    for name, value in getattr(result, "components", {}).items():
        diagnostics[f"similarity_{name}_mean"] = float(value.mean())
    transport = getattr(result, "transport", None)
    if transport:
        for key in ("mode", "alpha", "epsilon", "tau", "iterations", "marginal_error"):
            if key in transport and transport[key] is not None:
                diagnostics[f"transport_{key}"] = transport[key]
    return diagnostics


def _mask_resolution_from_dense(
    p: Tensor, valid_e: Tensor, floor: float = 0.01
) -> tuple[float, float]:
    """Mean within-graph edge-probability spread and its coverage fraction.

    ``p`` and ``valid_e`` are dense ``[G, U_max]`` (or ``[B, P, U_max]`` under
    pair-conditioned masking, which is flattened to rows).  Padded edges are
    excluded, and a row with fewer than two valid edges has no defined spread
    and is omitted rather than counted as zero.

    Returns ``(mean_sd, fraction_of_rows_with_sd >= floor)``; both are ``nan``
    when no row has a defined spread.
    """
    probabilities = p.detach().reshape(-1, p.shape[-1]).to(torch.float64)
    validity = valid_e.detach().reshape(-1, valid_e.shape[-1])
    counts = validity.sum(dim=-1)
    usable = counts >= 2
    if not bool(usable.any()):
        return float("nan"), float("nan")

    probabilities = probabilities[usable]
    validity = validity[usable]
    counts = counts[usable].to(torch.float64)
    weights = validity.to(torch.float64)
    mean = (probabilities * weights).sum(dim=-1) / counts
    centred = (probabilities - mean.unsqueeze(-1)) * weights
    # Population standard deviation over this row's valid edges, matching
    # numpy's default ddof=0 used by the record-based metric.
    variance = (centred.pow(2).sum(dim=-1) / counts).clamp_min(0.0)
    spreads = variance.sqrt()
    return (
        float(spreads.mean()),
        float((spreads >= float(floor)).to(torch.float64).mean()),
    )


def mask_diagnostics(mask_outputs: dict[str, Any]) -> dict[str, Any]:
    """Extract retention/fallback diagnostics from model mask_outputs."""
    diagnostics: dict[str, Any] = {}
    diagnostics.update(feature_mask_diagnostics(mask_outputs))
    for role in ("instance", "prototype"):
        out = mask_outputs.get(role)
        if not out or not out.get("active"):
            diagnostics[f"{role}_rho_p"] = float("nan")
            diagnostics[f"{role}_rho_sample"] = float("nan")
            diagnostics[f"{role}_rho_det"] = float("nan")
            diagnostics[f"{role}_fallback_count"] = 0
            diagnostics[f"{role}_fallback_rate"] = 0.0
            continue
        p = out["p"]
        b = out["b"]
        valid_e = out["valid_e"]
        rho_p = float((p * valid_e).sum() / valid_e.sum().clamp_min(1))
        rho_sample = float((b * valid_e).sum() / valid_e.sum().clamp_min(1))
        # Deterministic retention from mass-matched top-k uses the same b in eval.
        rho_det = rho_sample
        fallback_value = out.get("fallback", 0)
        fallback_count = (
            int(fallback_value.detach().cpu())
            if isinstance(fallback_value, torch.Tensor)
            else int(fallback_value)
        )
        num_graphs = int(valid_e.size(0))
        diagnostics[f"{role}_rho_p"] = rho_p
        diagnostics[f"{role}_rho_sample"] = rho_sample
        diagnostics[f"{role}_rho_det"] = rho_det
        diagnostics[f"{role}_fallback_count"] = fallback_count
        diagnostics[f"{role}_fallback_rate"] = float(fallback_count) / max(num_graphs, 1)
        # Within-graph edge-score RESOLUTION, computed from the validation
        # forward that already happened.  This is the quantity that separates
        # a genuine edge masker from a per-graph on/off gate, and recording it
        # per epoch costs no extra traversal.
        spread, coverage = _mask_resolution_from_dense(p, valid_e)
        diagnostics[f"{role}_mask_resolution"] = spread
        diagnostics[f"{role}_resolution_coverage"] = coverage
        # Node-task anchor diagnostics; absent for graph classification.
        for key in ("target_isolated_rate", "unreachable_edge_fraction"):
            if key in out:
                diagnostics[f"{role}_{key}"] = float(out[key])
    return diagnostics


def evaluate_state(
    model: Any,
    eval_data: list[Any],
    num_classes: int,
    state: tuple[str, str],
) -> dict[str, Any]:
    """Evaluate model under a specific FF/MF/FM/MM state."""
    model.eval()
    with torch.no_grad():
        batch = model._batchify_eval(eval_data).to(model.device)
        detailed = model.forward_detailed(batch, state=state, deterministic=True)
        metrics = prediction_metrics(
            detailed["prediction"].probabilities,
            batch.y.long(),
            num_classes,
        )
        diagnostics = mask_diagnostics(detailed["mask_outputs"])
        geometry = similarity_diagnostics(detailed.get("similarity"))
    return {**metrics, **diagnostics, **geometry}


def evaluate_four_state_panel(
    model: Any,
    eval_data: list[Any],
    num_classes: int,
) -> dict[str, dict[str, Any]]:
    """Evaluate FF/MF/FM/MM from the same checkpoint."""
    temporary_initialization = not bool(model.rationale_initialized)
    saved_rationale = None
    saved_hash = None
    saved_events = None
    if temporary_initialization:
        saved_rationale = {
            key: value.detach().clone()
            for key, value in model.rationale_encoder.state_dict().items()
        }
        saved_hash = model.rationale_init_source_hash.detach().clone()
        saved_events = [dict(event) for event in model.architecture_events]
        model.ensure_rationale_initialized("temporary_four_state_panel")
    try:
        return {
            "FF": evaluate_state(model, eval_data, num_classes, ("full", "full")),
            "MF": evaluate_state(model, eval_data, num_classes, ("learned", "full")),
            "FM": evaluate_state(model, eval_data, num_classes, ("full", "learned")),
            "MM": evaluate_state(model, eval_data, num_classes, ("learned", "learned")),
        }
    finally:
        if temporary_initialization:
            model.rationale_encoder.load_state_dict(saved_rationale, strict=True)
            model.rationale_init_source_hash.copy_(saved_hash)
            model.architecture_events = saved_events
            model.rationale_initialized.fill_(False)


# ---------------------------------------------------------------------------
# Structural rationale ground truth
# ---------------------------------------------------------------------------


def _role_unique_edge_arrays(
    output: dict[str, Any], graph_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique-edge probabilities, hard decisions and arc->uid map for one example."""
    topology = output["topo"]
    count = int(topology.uid_counts[graph_index])
    probabilities = output["p"][graph_index, :count].detach().cpu().numpy()
    hard = output["b"][graph_index, :count].detach().cpu().numpy().astype(bool)
    positions = torch.nonzero(topology.arc_graph == graph_index, as_tuple=False).flatten()
    arc_uid = topology.arc_uid[positions].detach().cpu().numpy().astype(np.int64)
    return probabilities, hard, arc_uid


def _unique_edge_truth(edge_truth: np.ndarray, arc_uid: np.ndarray, count: int) -> np.ndarray:
    """Collapse per-arc ground truth onto unique undirected edges."""
    unique = np.zeros(count, dtype=bool)
    for position, uid in enumerate(arc_uid):
        if edge_truth[position]:
            unique[uid] = True
    return unique


def _binary_scores(truth: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    if truth.size == 0 or truth.all() or not truth.any():
        return {"edge_auroc": float("nan"), "edge_auprc": float("nan")}
    return {
        "edge_auroc": float(roc_auc_score(truth, scores)),
        "edge_auprc": float(average_precision_score(truth, scores)),
    }


def _hard_scores(truth: np.ndarray, hard: np.ndarray) -> dict[str, float]:
    true_positive = float(np.logical_and(truth, hard).sum())
    predicted = float(hard.sum())
    actual = float(truth.sum())
    precision = true_positive / predicted if predicted else float("nan")
    recall = true_positive / actual if actual else float("nan")
    if precision != precision or recall != recall or precision + recall == 0:
        f1 = float("nan")
    else:
        f1 = 2 * precision * recall / (precision + recall)
    union = float(np.logical_or(truth, hard).sum())
    return {
        "hard_precision": precision,
        "hard_recall": recall,
        "hard_f1": f1,
        "hard_jaccard": true_positive / union if union else float("nan"),
    }


def _mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return float(np.mean(finite)) if finite else float("nan")


def _summarize_role(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0}
    keys = [
        "edge_auroc",
        "edge_auprc",
        "hard_precision",
        "hard_recall",
        "hard_f1",
        "hard_jaccard",
        "rho_p",
        "rho_det",
        "anchor_preserved",
    ]
    summary: dict[str, Any] = {"count": len(records), "count_records": len(records)}
    for key in keys:
        if any(key in record for record in records):
            values = [record.get(key, float("nan")) for record in records]
            summary[key] = _mean(values)
            defined = [float(v) for v in values if v is not None and np.isfinite(float(v))]
            summary[f"{key}_n_defined"] = len(defined)
            summary[f"{key}_n_total"] = len(values)
    pooled_truth = np.concatenate([record["_truth"] for record in records])
    pooled_scores = np.concatenate([record["_scores"] for record in records])
    pooled_hard = np.concatenate([record["_hard"] for record in records])
    summary["pooled"] = {
        **_binary_scores(pooled_truth, pooled_scores),
        **_hard_scores(pooled_truth, pooled_hard),
    }
    return summary


def _strip(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: value for key, value in record.items() if not key.startswith("_")}
        for record in records
    ]


def rationale_report(
    model: Any,
    bundle: Any,
    test_candidates: list[Any],
    test_data: list[Any],
) -> dict[str, Any]:
    """Structural rationale metrics against the dataset's ground truth.

    Reported separately for the instance and prototype roles, stratified by
    the dataset's example strata (for the spatial simulation: the latent niche
    subtype).  Faithfulness interventions reuse the production mask path.
    """
    stage = getattr(model, "_active_stage", None)
    state = (
        (stage.instance_mask, stage.prototype_mask)
        if stage is not None
        else ("learned", "learned")
    )
    if state == ("full", "full"):
        return {
            "status": "unavailable",
            "reason": "the final stage state is FF; there is no rationale to score",
        }
    if not bundle.truth:
        return {
            "status": "unavailable",
            "reason": f"dataset {bundle.name!r} supplies no structural ground truth",
        }

    model.eval()
    with torch.no_grad():
        batch = model._batchify_eval(test_data).to(model.device)
        detailed = model.forward_detailed(batch, state=state, deterministic=True)

    role_sources = {
        "instance": [item.graph_id for item in test_candidates],
        "prototype": list(model.bank.parent_ids),
    }
    report: dict[str, Any] = {
        "status": "available",
        "state": "".join("F" if value == "full" else "M" for value in state),
    }

    for role, graph_ids in role_sources.items():
        output = detailed["mask_outputs"][role]
        if not output.get("active"):
            report[role] = {"status": "inactive"}
            continue
        records: list[dict[str, Any]] = []
        for index, graph_id in enumerate(graph_ids):
            truth_record = bundle.truth.get(graph_id)
            if truth_record is None:
                continue
            probabilities, hard, arc_uid = _role_unique_edge_arrays(output, index)
            count = probabilities.shape[0]
            truth = _unique_edge_truth(truth_record["edge_truth"], arc_uid, count)
            record: dict[str, Any] = {
                "graph_id": graph_id,
                "stratum": bundle.strata.get(graph_id, "unknown"),
                "niche": bundle.example_metadata.get(graph_id, {}).get("niche"),
                "rho_p": float(probabilities.mean()) if count else float("nan"),
                "rho_det": float(hard.mean()) if count else float("nan"),
                **_binary_scores(truth, probabilities),
                **_hard_scores(truth, hard),
                "_truth": truth,
                "_scores": probabilities,
                "_hard": hard,
            }
            target = bundle.example_metadata.get(graph_id, {}).get("target_node_id")
            if target is not None:
                record["anchor_preserved"] = 1.0
            records.append(record)
        by_stratum: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            by_stratum.setdefault(str(record["niche"] or record["stratum"]), []).append(record)
        report[role] = {
            "status": "available",
            "overall": _summarize_role(records),
            "by_niche": {key: _summarize_role(value) for key, value in sorted(by_stratum.items())},
            "per_example": _strip(records),
            "target_isolated_rate": output.get("target_isolated_rate"),
            "unreachable_edge_fraction": output.get("unreachable_edge_fraction"),
        }

    report["faithfulness"] = faithfulness_report(model, batch, detailed, state)
    return report


def faithfulness_report(
    model: Any,
    batch: Any,
    detailed: dict[str, Any],
    state: tuple[str, str],
) -> dict[str, Any]:
    """Sufficiency and necessity on the canonical hard rationale.

    Sufficiency is the prediction made from the rationale (the production
    forward).  Necessity deletes exactly the retained edges and re-predicts
    through the same stage, predictor and deterministic semantics.
    """
    labels = batch.y.long()
    base = detailed["prediction"].probabilities.detach()
    true_probability = base.gather(1, labels.view(-1, 1)).squeeze(1)
    base_predictions = base.argmax(dim=-1)

    overrides: dict[str, Any] = {}
    for role in ("instance", "prototype"):
        output = detailed["mask_outputs"][role]
        if output.get("active"):
            source = output.get("pair_masks", output)
            retained = source["b"] > 0.5
            overrides[role] = (~retained & source["valid_e"]).to(torch.float32)
    if not overrides:
        return {"status": "inactive"}

    with torch.no_grad():
        try:
            deleted = model.forward_detailed(
                batch, state=state, deterministic=True, mask_override=overrides
            )
        except ValueError as exc:
            return {"status": "unavailable", "reason": str(exc)}
    deleted_probabilities = deleted["prediction"].probabilities.detach()
    deleted_true = deleted_probabilities.gather(1, labels.view(-1, 1)).squeeze(1)

    return {
        "status": "available",
        "sufficiency_true_class_probability": float(true_probability.mean()),
        "sufficiency_accuracy": float((base_predictions == labels).float().mean()),
        "necessity_true_class_probability": float(deleted_true.mean()),
        "necessity_accuracy": float(
            (deleted_probabilities.argmax(dim=-1) == labels).float().mean()
        ),
        "necessity_probability_drop": float((true_probability - deleted_true).mean()),
        "necessity_flip_rate": float(
            (deleted_probabilities.argmax(dim=-1) != base_predictions).float().mean()
        ),
    }


# ---------------------------------------------------------------------------
# Prototype behaviour
# ---------------------------------------------------------------------------


def _entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return float("nan")
    probabilities = counts[counts > 0] / total
    return float(-(probabilities * np.log(probabilities)).sum())


def _normalized_mutual_information(rows: list[tuple[Any, Any]]) -> float:
    if not rows:
        return float("nan")
    left = sorted({item[0] for item in rows})
    right = sorted({item[1] for item in rows})
    if len(left) < 2 or len(right) < 2:
        return float("nan")
    from sklearn.metrics import normalized_mutual_info_score

    left_index = {value: index for index, value in enumerate(left)}
    right_index = {value: index for index, value in enumerate(right)}
    return float(
        normalized_mutual_info_score(
            [left_index[a] for a, _ in rows], [right_index[b] for _, b in rows]
        )
    )


def _prototype_rationale_sets(
    model: Any, detailed: dict[str, Any]
) -> dict[int, set[tuple[int, int]]]:
    """Global-id edge set of each prototype slot's deterministic rationale."""
    output = detailed["mask_outputs"]["prototype"]
    if not output.get("active"):
        return {}
    sets: dict[int, set[tuple[int, int]]] = {}
    for slot_index, slot in enumerate(model.bank.slots):
        parent = slot.parent
        globals_ = getattr(parent, "global_node_ids", None)
        _, hard, arc_uid = _role_unique_edge_arrays(output, slot_index)
        arcs = parent.edge_index.detach().cpu().numpy()
        selected: set[tuple[int, int]] = set()
        for position, uid in enumerate(arc_uid):
            if not hard[uid]:
                continue
            u, v = int(arcs[0, position]), int(arcs[1, position])
            if globals_ is not None:
                u, v = int(globals_[u]), int(globals_[v])
            selected.add((min(u, v), max(u, v)))
        sets[slot_index] = selected
    return sets


def prototype_report(model: Any, bundle: Any, test_data: list[Any]) -> dict[str, Any]:
    """Prototype usage, specialization and redundancy at the final checkpoint."""
    if model.bank is None:
        return {"status": "unavailable", "reason": "no prototype bank"}
    stage = getattr(model, "_active_stage", None)
    state = (stage.instance_mask, stage.prototype_mask) if stage is not None else ("full", "full")
    model.eval()
    with torch.no_grad():
        batch = model._batchify_eval(test_data).to(model.device)
        detailed = model.forward_detailed(batch, state=state, deterministic=True)

    prediction = detailed["prediction"]
    attribution = prediction.attribution.detach().cpu()  # [B, C, K]
    similarities = detailed["similarities"].detach().cpu()  # [B, C, K]
    scores = prediction.class_scores.detach().cpu()
    labels = batch.y.long().cpu()
    predicted = prediction.probabilities.detach().cpu().argmax(dim=-1)

    num_examples, num_classes, k_per_class = similarities.shape
    slots = list(model.bank.slots)
    graph_ids = [str(getattr(item, "graph_id", "")) for item in test_data]

    usage = np.zeros(num_classes * k_per_class, dtype=np.int64)
    assignments: list[dict[str, Any]] = []
    pairs: list[tuple[Any, Any]] = []
    for index in range(num_examples):
        true_class = int(labels[index])
        winning_k = int(attribution[index, int(predicted[index])].argmax())
        slot_index = int(predicted[index]) * k_per_class + winning_k
        usage[slot_index] += 1
        true_k = int(attribution[index, true_class].argmax())
        other = scores[index].clone()
        other[true_class] = float("-inf")
        niche = bundle.example_metadata.get(graph_ids[index], {}).get("niche")
        assignments.append(
            {
                "graph_id": graph_ids[index],
                "true_class": true_class,
                "predicted_class": int(predicted[index]),
                "winning_slot": slots[slot_index].slot_id,
                "true_class_slot": slots[true_class * k_per_class + true_k].slot_id,
                "niche": niche,
                "true_class_similarity": float(similarities[index, true_class, true_k]),
                "nearest_competing_similarity": float(
                    max(
                        float(similarities[index, c].max())
                        for c in range(num_classes)
                        if c != true_class
                    )
                ),
                "true_class_margin": float(scores[index, true_class] - other.max()),
            }
        )
        if niche is not None:
            pairs.append((slots[true_class * k_per_class + true_k].slot_id, niche))

    counts = usage.astype(np.float64)
    entropy = _entropy(counts)
    report: dict[str, Any] = {
        "status": "available",
        "state": "".join("F" if value == "full" else "M" for value in state),
        "num_slots": len(slots),
        "assignment_entropy": entropy,
        "effective_num_prototypes": float(np.exp(entropy)) if entropy == entropy else float("nan"),
        "unused_slots": [slots[index].slot_id for index in range(len(slots)) if usage[index] == 0],
        "slots": [
            {
                "slot_id": slot.slot_id,
                "class_index": slot.class_index,
                "parent_graph_id": slot.parent_id,
                "source_graph_id": slot.source_graph_id,
                "target_node_id": slot.target_node_id,
                "parent_niche": bundle.example_metadata.get(slot.parent_id, {}).get("niche"),
                "assignment_count": int(usage[index]),
                "usage_fraction": float(usage[index]) / max(num_examples, 1),
            }
            for index, slot in enumerate(slots)
        ],
        "duplicate_parent_count": len(slots) - len({slot.parent_id for slot in slots}),
        "mean_true_class_margin": _mean([record["true_class_margin"] for record in assignments]),
        "mean_true_class_similarity": _mean(
            [record["true_class_similarity"] for record in assignments]
        ),
        "mean_nearest_competing_similarity": _mean(
            [record["nearest_competing_similarity"] for record in assignments]
        ),
        "assignments": assignments,
    }
    # Within-class prototype redundancy in embedding space.
    from .similarity.embedding import task_readout

    prototype_embeddings = task_readout(detailed["prototype_view"], model.task).detach().cpu()
    normalized = torch.nn.functional.normalize(prototype_embeddings, dim=-1)
    redundancy: dict[str, float] = {}
    for class_index in range(num_classes):
        start = class_index * k_per_class
        block = normalized[start : start + k_per_class]
        if k_per_class < 2:
            redundancy[f"class_{class_index}"] = float("nan")
            continue
        gram = block @ block.T
        mask = ~torch.eye(k_per_class, dtype=torch.bool)
        redundancy[f"class_{class_index}"] = float(gram[mask].mean())
    report["within_class_prototype_similarity"] = redundancy

    # Rationale overlap between prototype slots, on global ids when available.
    rationale_sets = _prototype_rationale_sets(model, detailed)
    if rationale_sets:
        overlaps: dict[str, float] = {}
        for class_index in range(num_classes):
            values = []
            for a in range(k_per_class):
                for b in range(a + 1, k_per_class):
                    left = rationale_sets[class_index * k_per_class + a]
                    right = rationale_sets[class_index * k_per_class + b]
                    union = left | right
                    values.append(len(left & right) / len(union) if union else float("nan"))
            overlaps[f"class_{class_index}"] = _mean(values) if values else float("nan")
        report["prototype_rationale_overlap"] = overlaps

    # Specialization against the known latent within-class modes.
    if pairs:
        contingency: dict[str, dict[str, int]] = {}
        for slot_id, niche in pairs:
            contingency.setdefault(slot_id, {}).setdefault(niche, 0)
            contingency[slot_id][niche] += 1
        purity = {
            slot_id: max(row.values()) / sum(row.values()) for slot_id, row in contingency.items()
        }
        per_class_nmi = {}
        for class_index in range(num_classes):
            prefix = f"class_{class_index}_"
            subset = [item for item in pairs if item[0].startswith(prefix)]
            per_class_nmi[f"class_{class_index}"] = _normalized_mutual_information(subset)
        report["niche_specialization"] = {
            "contingency": {
                key: dict(sorted(value.items())) for key, value in sorted(contingency.items())
            },
            "slot_purity": dict(sorted(purity.items())),
            "nmi_overall": _normalized_mutual_information(pairs),
            "nmi_per_class": per_class_nmi,
        }
    return report


def aggregate_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate per-fold metrics into mean/SD."""
    keys = ["accuracy", "balanced_accuracy", "roc_auc", "ce"]
    result: dict[str, Any] = {}
    for key in keys:
        values = np.asarray([float(m[key]) for m in fold_metrics if m[key] == m[key]])
        if values.size == 0:
            result[f"{key}_mean"] = float("nan")
            result[f"{key}_sd"] = float("nan")
            continue
        result[f"{key}_mean"] = float(values.mean())
        result[f"{key}_sd"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
    return result
