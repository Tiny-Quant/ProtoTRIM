"""Clean Spatial v4 witness and structural diagnostics (reporting only).

Ported verbatim in definition from the historical ``master`` implementation
(``diagnostics/spatial_v4_clean.py``) onto the ``recon`` record and bundle
interfaces. It consumes only canonical deterministic ``RunRecords`` and the
bundle's ground-truth dictionaries; it never runs the model and never changes
model state. Model-intervention diagnostics (core-edge deletion, program
reassignment) are intentionally not ported in this phase.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..records import RoleRecord, RunRecords, collapse_arc_truth


def _scores(truth: np.ndarray, values: np.ndarray) -> dict[str, float | None]:
    labels = np.asarray(truth, dtype=bool).reshape(-1)
    scores = np.asarray(values, dtype=np.float64).reshape(-1)
    if labels.size != scores.size or not labels.any() or labels.all():
        return {"auroc": None, "auprc": None}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
    }


def _hard_scores(truth: np.ndarray, hard: np.ndarray) -> dict[str, float | None]:
    labels = np.asarray(truth, dtype=bool).reshape(-1)
    selected = np.asarray(hard, dtype=bool).reshape(-1)
    tp = int(np.sum(labels & selected))
    fp = int(np.sum(~labels & selected))
    fn = int(np.sum(labels & ~selected))
    return {
        "precision": float(tp / (tp + fp)) if tp + fp else None,
        "recall": float(tp / (tp + fn)) if tp + fn else None,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None,
    }


def _mean(values: list[float | None]) -> float | None:
    defined = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(defined)) if defined else None


def _collapse(record: RoleRecord, truth_record: dict[str, Any], key: str) -> np.ndarray:
    if record.arc_uid is None or key not in truth_record:
        return np.zeros(record.num_edges, dtype=bool)
    return collapse_arc_truth(
        np.asarray(truth_record[key], dtype=bool),
        np.asarray(record.arc_uid, dtype=np.int64),
        record.num_edges,
    )


def _matched_random_bgr(
    background: np.ndarray,
    hard_count: int,
    *,
    seed_material: str,
    repeats: int,
) -> list[float]:
    background = np.asarray(background, dtype=bool)
    if not background.any() or hard_count < 0:
        return []
    digest = hashlib.sha256(seed_material.encode()).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(seed)
    n_edges = int(background.size)
    k = min(int(hard_count), n_edges)
    values = []
    for _ in range(int(repeats)):
        selected = np.zeros(n_edges, dtype=bool)
        if k:
            selected[rng.choice(n_edges, size=k, replace=False)] = True
        values.append(1.0 - float(np.sum(selected & background)) / int(background.sum()))
    return values


def _unit_metrics(
    role_record: RoleRecord,
    truth_record: dict[str, Any],
    *,
    archetype: str,
    graph_id: str,
    random_repeats: int,
) -> dict[str, Any] | None:
    if not role_record.structural_active or role_record.edge_probabilities is None:
        return None
    probabilities = np.asarray(role_record.edge_probabilities, dtype=np.float64)
    hard = np.asarray(role_record.edge_hard, dtype=bool)
    core = _collapse(role_record, truth_record, "core_edge_truth")
    potential = _collapse(role_record, truth_record, "potential_rationale_edge_truth")
    background = _collapse(role_record, truth_record, "background_edge_truth")
    ambiguous = _collapse(role_record, truth_record, "ambiguous_edge_truth")
    scorable = ~ambiguous
    relation_background = background & scorable
    relation_positive = potential & scorable

    core_scores = _scores(core, probabilities)
    potential_scores = _scores(
        (potential & scorable)[scorable], probabilities[scorable]
    )
    # The background-vs-explanatory score uses positive explanatory edges and
    # validated background negatives; ambiguous edges are excluded.
    binary = relation_positive | relation_background
    explanation_vs_background = _scores(
        relation_positive[binary], probabilities[binary]
    ) if binary.any() else {"auroc": None, "auprc": None}
    bgr = (
        1.0 - float(np.sum(hard & relation_background)) / int(relation_background.sum())
        if relation_background.any()
        else None
    )
    witness_hits: list[bool] = []
    for index in range(4):
        witness = _collapse(role_record, truth_record, f"witness_family_{index}_truth")
        if witness.any():
            witness_hits.append(bool(np.all(hard[witness])))
    designated_witness = _collapse(role_record, truth_record, "witness_family_0_truth")
    full_core = bool(np.all(hard[core])) if core.any() else False
    any_core = bool(np.any(hard[core])) if core.any() else False
    relation_preserved = any_core if archetype == "distributed" else full_core
    random_values = _matched_random_bgr(
        relation_background,
        int(hard.sum()),
        seed_material=f"clean-bgr|{graph_id}|{role_record.role}",
        repeats=random_repeats,
    )
    return {
        "graph_id": graph_id,
        "archetype": archetype,
        "num_edges": int(role_record.num_edges),
        "num_background_edges": int(relation_background.sum()),
        "num_ambiguous_edges": int(ambiguous.sum()),
        "ambiguity_fraction": float(ambiguous.mean()) if ambiguous.size else None,
        "rho_p": float(probabilities.mean()) if probabilities.size else None,
        "rho_hard": float(hard.mean()) if hard.size else None,
        "bgr": bgr,
        "background_retention": (
            float(np.mean(hard[relation_background])) if relation_background.any() else None
        ),
        "background_probability_retention": (
            float(np.mean(probabilities[relation_background]))
            if relation_background.any()
            else None
        ),
        "core": {
            **core_scores,
            **_hard_scores(core, hard),
            "full_core_preserved": full_core,
            "any_core_edge_preserved": any_core,
            "class_consistent_relation_preserved": relation_preserved,
        },
        "potential_rationale": {
            **potential_scores,
            **_hard_scores(potential, hard),
            "designated_witness_preserved": (
                bool(np.all(hard[designated_witness])) if designated_witness.any() else None
            ),
            "complete_witness_preserved": bool(any(witness_hits)),
            "witness_hits": witness_hits,
        },
        "background_vs_explanatory": explanation_vs_background,
        "matched_random_bgr_mean": _mean(random_values),
        "matched_random_bgr_q05": (
            float(np.quantile(random_values, 0.05)) if random_values else None
        ),
        "matched_random_bgr_q95": (
            float(np.quantile(random_values, 0.95)) if random_values else None
        ),
        "target_isolated": role_record.target_isolated,
    }


def _role_units(
    records: RunRecords,
    bundle: Any,
    role: str,
    *,
    random_repeats: int,
) -> list[dict[str, Any]]:
    units: list[tuple[str, RoleRecord]]
    if role == "instance":
        units = [(item.graph_id, item.instance) for item in records.examples]
    elif role == "prototype":
        units = [(item.parent_graph_id, item.rationale) for item in records.prototypes]
    else:
        raise ValueError(f"unknown rationale role: {role}")
    result = []
    for graph_id, role_record in units:
        truth_record = bundle.truth.get(graph_id)
        if truth_record is None:
            continue
        metadata = bundle.example_metadata.get(graph_id, {})
        metric = _unit_metrics(
            role_record,
            truth_record,
            archetype=str(metadata.get("archetype", "unknown")),
            graph_id=str(graph_id),
            random_repeats=random_repeats,
        )
        if metric is not None:
            if role == "instance":
                metric["class_index"] = int(
                    next(
                        example.true_label
                        for example in records.examples
                        if example.graph_id == graph_id
                    )
                )
            if role == "prototype":
                metric["class_index"] = int(
                    next(
                        prototype.class_index
                        for prototype in records.prototypes
                        if prototype.parent_graph_id == graph_id
                    )
                )
            result.append(metric)
    return result


def _summarize_units(
    units: list[dict[str, Any]], *, group_by_archetype: bool = True
) -> dict[str, Any]:
    if not units:
        return {"status": "not_applicable", "reason": "no active units with clean truth"}
    result = {
        "status": "available",
        "n_units": len(units),
        "bgr": _mean([item["bgr"] for item in units]),
        "background_retention": _mean([item["background_retention"] for item in units]),
        "background_probability_retention": _mean(
            [item["background_probability_retention"] for item in units]
        ),
        "expected_retention": _mean([item["rho_p"] for item in units]),
        "hard_retention": _mean([item["rho_hard"] for item in units]),
        "ambiguity_fraction": _mean([item["ambiguity_fraction"] for item in units]),
        "core_auroc": _mean([item["core"]["auroc"] for item in units]),
        "core_auprc": _mean([item["core"]["auprc"] for item in units]),
        "core_hard_precision": _mean([item["core"]["precision"] for item in units]),
        "core_hard_recall": _mean([item["core"]["recall"] for item in units]),
        "full_core_preservation_rate": float(
            np.mean([item["core"]["full_core_preserved"] for item in units])
        ),
        "relation_preservation_rate": float(
            np.mean([item["core"]["class_consistent_relation_preserved"] for item in units])
        ),
        "witness_success_rate": float(
            np.mean([item["potential_rationale"]["complete_witness_preserved"] for item in units])
        ),
        "designated_witness_success_rate": _mean(
            [item["potential_rationale"]["designated_witness_preserved"] for item in units]
        ),
        "potential_auroc": _mean(
            [item["potential_rationale"]["auroc"] for item in units]
        ),
        "potential_auprc": _mean(
            [item["potential_rationale"]["auprc"] for item in units]
        ),
        "potential_hard_precision": _mean(
            [item["potential_rationale"]["precision"] for item in units]
        ),
        "potential_hard_recall": _mean(
            [item["potential_rationale"]["recall"] for item in units]
        ),
        "background_vs_explanatory_auroc": _mean(
            [item["background_vs_explanatory"]["auroc"] for item in units]
        ),
        "background_vs_explanatory_auprc": _mean(
            [item["background_vs_explanatory"]["auprc"] for item in units]
        ),
        "matched_random_bgr_mean": _mean([item["matched_random_bgr_mean"] for item in units]),
        "target_isolation_rate": _mean(
            [float(bool(item["target_isolated"])) for item in units]
        ),
        "per_unit": units,
    }
    if group_by_archetype:
        result["by_archetype"] = {
            archetype: _summarize_units(
                [item for item in units if item["archetype"] == archetype],
                group_by_archetype=False,
            )
            for archetype in sorted({str(item["archetype"]) for item in units})
        }
    return result


def _feature_metrics(
    records: RunRecords, bundle: Any, role: str
) -> dict[str, Any]:
    if role == "instance":
        units = [(item.graph_id, item.instance) for item in records.examples]
    else:
        units = [(item.parent_graph_id, item.rationale) for item in records.prototypes]
    positives = np.asarray(bundle.metadata["predictive_feature_indices"], dtype=np.int64)
    contexts = np.asarray(bundle.metadata["context_feature_indices"], dtype=np.int64)
    backgrounds = np.asarray(bundle.metadata["background_feature_indices"], dtype=np.int64)
    # Separate background groups are DERIVED from existing feature_groups metadata.
    # The dataset bundle is not modified.  The pooled background_feature_indices
    # must equal pure background union housekeeping; otherwise fail loudly.
    groups = bundle.metadata["feature_groups"]
    pure_background = np.asarray(groups["background"], dtype=np.int64)
    housekeeping = np.asarray(groups["housekeeping"], dtype=np.int64)
    if set(backgrounds.tolist()) != set(pure_background.tolist()) | set(housekeeping.tolist()):
        raise ValueError("background_feature_indices != feature_groups background + housekeeping")
    signal_vs_background = np.concatenate([positives, pure_background, housekeeping])
    rows = []
    for graph_id, rationale in units:
        if not rationale.feature_active or rationale.feature_probabilities is None:
            continue
        probabilities = np.asarray(rationale.feature_probabilities, dtype=np.float64)
        hard = np.asarray(rationale.feature_hard, dtype=bool)
        truth = np.zeros(probabilities.size, dtype=bool)
        truth[positives[positives < probabilities.size]] = True
        # Context genes are excluded from the signal-versus-background comparison.
        sb_index = signal_vs_background[signal_vs_background < probabilities.size]
        sb_truth = np.isin(sb_index, positives)
        sb_scores = _scores(sb_truth, probabilities[sb_index])
        rows.append(
            {
                "graph_id": graph_id,
                "informative_auroc": _scores(truth, probabilities)["auroc"],
                "informative_auprc": _scores(truth, probabilities)["auprc"],
                "hard_precision": _hard_scores(truth, hard)["precision"],
                "hard_recall": _hard_scores(truth, hard)["recall"],
                "informative_retention": float(hard[positives].mean()),
                "context_retention": float(hard[contexts].mean()),
                "background_retention": float(hard[backgrounds].mean()),
                "pure_background_retention": float(hard[pure_background].mean()),
                "housekeeping_retention": float(hard[housekeeping].mean()),
                "signal_vs_background_auroc": sb_scores["auroc"],
                "signal_vs_background_auprc": sb_scores["auprc"],
                "overall_hard_retention": float(hard.mean()),
                "overall_expected_retention": float(probabilities.mean()),
            }
        )
    return {
        "status": "available" if rows else "not_applicable",
        "role": role,
        "n_units": len(rows),
        "informative_auroc": _mean([item["informative_auroc"] for item in rows]),
        "informative_auprc": _mean([item["informative_auprc"] for item in rows]),
        "hard_precision": _mean([item["hard_precision"] for item in rows]),
        "hard_recall": _mean([item["hard_recall"] for item in rows]),
        "informative_retention": _mean([item["informative_retention"] for item in rows]),
        "context_retention": _mean([item["context_retention"] for item in rows]),
        "background_retention": _mean([item["background_retention"] for item in rows]),
        "pure_background_retention": _mean([item["pure_background_retention"] for item in rows]),
        "housekeeping_retention": _mean([item["housekeeping_retention"] for item in rows]),
        "signal_vs_background_auroc": _mean([item["signal_vs_background_auroc"] for item in rows]),
        "signal_vs_background_auprc": _mean([item["signal_vs_background_auprc"] for item in rows]),
        "overall_hard_retention": _mean([item["overall_hard_retention"] for item in rows]),
        "overall_expected_retention": _mean([item["overall_expected_retention"] for item in rows]),
        "per_unit": rows,
    }


def _prototype_archetype_summary(records: RunRecords, bundle: Any) -> dict[str, Any]:
    parents = {int(item.class_index): [] for item in records.prototypes}
    parent_by_slot: dict[tuple[int, int], str | None] = {}
    for prototype in records.prototypes:
        archetype = bundle.example_metadata.get(prototype.parent_graph_id, {}).get("archetype")
        parents[int(prototype.class_index)].append(
            {"slot_id": prototype.slot_id, "parent_graph_id": prototype.parent_graph_id,
             "archetype": archetype}
        )
        parent_by_slot[(int(prototype.class_index), int(prototype.slot_index))] = archetype

    usage: dict[int, dict[int, int]] = {class_index: {} for class_index in parents}
    matched: dict[int, list[float]] = defaultdict(list)
    mismatched: dict[int, list[float]] = defaultdict(list)
    for example in records.examples:
        class_index = int(example.true_label)
        slot = int(example.assigned_slot)
        class_usage = usage.setdefault(class_index, {})
        class_usage[slot] = class_usage.get(slot, 0) + 1
        instance_archetype = bundle.example_metadata.get(example.graph_id, {}).get("archetype")
        similarities = np.asarray(example.similarities, dtype=np.float64)[class_index]
        for slot_index, similarity in enumerate(similarities):
            parent_archetype = parent_by_slot.get((class_index, slot_index))
            if parent_archetype is None or instance_archetype is None:
                continue
            target = matched if str(parent_archetype) == str(instance_archetype) else mismatched
            target[class_index].append(float(similarity))
    return {
        "parent_archetypes_by_class": {
            str(class_index): values for class_index, values in sorted(parents.items())
        },
        "assignment_counts_by_class": {
            str(class_index): {
                str(slot): int(count) for slot, count in sorted(counts.items())
            }
            for class_index, counts in sorted(usage.items())
        },
        "same_class_matched_archetype_similarity": {
            str(class_index): _mean(values) for class_index, values in sorted(matched.items())
        },
        "same_class_mismatched_archetype_similarity": {
            str(class_index): _mean(values) for class_index, values in sorted(mismatched.items())
        },
        "comparison_status_by_class": {
            str(class_index): (
                "available" if matched.get(class_index) and mismatched.get(class_index)
                else "unavailable: parent bank lacks one archetype"
            )
            for class_index in sorted(parents)
        },
    }


def _prediction_by_archetype(records: RunRecords, bundle: Any) -> dict[str, Any]:
    """Prediction accuracy by the simulator's declared structural archetype."""
    from sklearn.metrics import balanced_accuracy_score

    grouped: dict[str, list[Any]] = defaultdict(list)
    for example in records.examples:
        metadata = bundle.example_metadata.get(example.graph_id, {})
        archetype = str(metadata.get("archetype", "unknown"))
        grouped[archetype].append(example)
    output: dict[str, Any] = {}
    for archetype, examples in sorted(grouped.items()):
        truth = np.asarray([item.true_label for item in examples], dtype=np.int64)
        prediction = np.asarray([item.predicted_label for item in examples], dtype=np.int64)
        output[archetype] = {
            "n_examples": len(examples),
            "accuracy": float(np.mean(truth == prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        }
    return output


def clean_spatial_diagnostics(
    records: RunRecords, bundle: Any, *, random_repeats: int = 128
) -> dict[str, Any]:
    """Compute clean relation metrics from the canonical deterministic records."""
    roles = {}
    for role in ("instance", "prototype"):
        units = _role_units(records, bundle, role, random_repeats=random_repeats)
        by_class = {}
        for class_index in sorted({int(item["class_index"]) for item in units}):
            by_class[str(class_index)] = _summarize_units(
                [item for item in units if int(item["class_index"]) == class_index]
            )
        roles[role] = {
            "structure": _summarize_units(units),
            "structure_by_class": by_class,
            "features": _feature_metrics(records, bundle, role),
        }
    return {
        "schema_version": "prototrim2.spatial_v4_clean.diagnostics.v1",
        "edge_units": "unique_undirected_edges",
        "background_definition": (
            "outside union of validated complete witnesses; ambiguous excluded"
        ),
        "matched_random": {
            "method": "uniform fixed-size edge samples matched to each deterministic hard mask",
            "repeats_per_unit": int(random_repeats),
        },
        "roles": roles,
        "prediction_by_archetype": _prediction_by_archetype(records, bundle),
        "prototype_archetype_specialization": _prototype_archetype_summary(records, bundle),
        "prototype_parents": [
            {
                "slot_id": prototype.slot_id,
                "class_index": int(prototype.class_index),
                "parent_graph_id": prototype.parent_graph_id,
                "archetype": bundle.example_metadata.get(prototype.parent_graph_id, {}).get(
                    "archetype"
                ),
            }
            for prototype in records.prototypes
        ],
    }
