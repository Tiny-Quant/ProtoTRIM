"""Atomic single-split runner for ProtoTRIM2.

The runner holds scientific policy: which dataset, which split, which
artifacts.  It holds no model mathematics.  Both supported run kinds go
through the same split, the same optimizer policy and the same evaluation
procedure, so that the capacity control is comparable to ProtoTRIM by
construction.
"""

from __future__ import annotations

import json
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data

from .diagnostics.a0 import A0MaskHealthAccumulator
from .config import ProtoTRIM2Config, config_to_dict
from .training.control import EncoderLinearControl, train_control
from .data import DatasetBundle, load_dataset
from .diagnostics import spatial_diagnostics
from .diagnostics.spatial_witness import clean_spatial_diagnostics
from .evaluation import (
    evaluate_four_state_panel,
    evaluate_state,
    per_class_metrics,
    prediction_metrics,
    prototype_report,
    rationale_report,
)
from .identity import (
    LEGACY_TRAIN_TEST,
    SplitSpec,
    describe_identity,
    experiment_signature,
)
from .metrics import (
    build_metrics_payload,
    dataset_diagnostics_supported,
    dataset_supports,
    noise_feature_indices,
    subtype_labels,
)
from .metrics.macro_f1 import macro_f1_block, prediction_counts_from_confusion
from .model import ProtoTRIM2
from .outputs import ProtoTRIM2Run, run_id
from .provenance import source_identity
from .records import collect_run_records, records_to_payload
from .reporting.baseline_figures import structural_macro_f1_audit
from .reporting.run_reporting import write_run_reporting
from .reporting.summary import build_summary
from .model.selection import GraphCandidate
from .training.stages import select_stage_epoch_with_status
from .training.trainer import ProtoTRIM2Trainer

SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

#: A stratum must be able to contribute to all three splits.
MIN_STRATUM_SIZE = 3


def split_strata(bundle: DatasetBundle) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Group examples into split strata, merging undersized ones explicitly.

    Strata are dataset-defined: the class label for graph tasks, and
    (domain, niche) for the spatial simulation so that every within-class
    configuration is represented in every split.  A stratum with fewer than
    ``MIN_STRATUM_SIZE`` examples cannot reach all three splits, so it is
    merged into its class-level stratum.  The merge is returned and recorded
    rather than applied silently.
    """
    groups: dict[str, list[str]] = {}
    class_of: dict[str, str] = {}
    for item in bundle.examples:
        key = bundle.stratum(item.graph_id)
        groups.setdefault(key, []).append(item.graph_id)
        class_of[key] = f"class_{int(item.label)}"

    merges: dict[str, str] = {}
    merged: dict[str, list[str]] = {
        key: list(value) for key, value in sorted(groups.items()) if len(value) >= MIN_STRATUM_SIZE
    }
    undersized = [key for key in sorted(groups) if len(groups[key]) < MIN_STRATUM_SIZE]
    for key in undersized:
        same_class = [other for other in sorted(merged) if class_of.get(other) == class_of[key]]
        if same_class:
            destination = max(same_class, key=lambda name: (len(merged[name]), name))
        else:
            destination = class_of[key]
            merged.setdefault(destination, [])
            class_of.setdefault(destination, class_of[key])
        merges[key] = destination
        merged[destination].extend(groups[key])
    return {key: sorted(value) for key, value in merged.items()}, merges


def _stratified_split(bundle: DatasetBundle, seed: int) -> dict[str, list[str]]:
    """Deterministic per-stratum 70/15/15 split."""
    groups, _ = split_strata(bundle)
    rng = np.random.default_rng(int(seed))
    split: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for key in sorted(groups):
        members = sorted(groups[key])
        order = rng.permutation(len(members))
        shuffled = [members[int(index)] for index in order]
        total = len(shuffled)
        if total < MIN_STRATUM_SIZE:
            raise ValueError(
                f"stratum {key!r} has only {total} examples; it cannot be split "
                "into train/validation/test"
            )
        n_validation = max(1, int(round(total * SPLIT_FRACTIONS[1])))
        n_test = max(1, int(round(total * SPLIT_FRACTIONS[2])))
        n_train = total - n_validation - n_test
        if n_train < 1:
            n_train, n_validation, n_test = total - 2, 1, 1
        split["train"].extend(shuffled[:n_train])
        split["validation"].extend(shuffled[n_train : n_train + n_validation])
        split["test"].extend(shuffled[n_train + n_validation :])
    return {key: sorted(value) for key, value in split.items()}


def split_generation_seed(config: ProtoTRIM2Config) -> int:
    """Seed that GENERATES the split, independent of the training seed.

    Falls back to ``training.seed`` when ``dataset.split_seed`` is absent, so
    existing configs keep their current split membership.
    """
    declared = config.dataset.split_seed
    return int(config.training.seed if declared is None else declared)


def _section_heldout_split(bundle: DatasetBundle, seed: int) -> dict[str, list[str]]:
    """Assign complete v1 sections to train/validation/test partitions."""
    section_by_graph = {
        item.graph_id: str(bundle.example_metadata[item.graph_id]["section_id"])
        for item in bundle.examples
    }
    sections = sorted(set(section_by_graph.values()))
    if len(sections) < 3:
        raise ValueError("section_heldout requires at least three independent sections")
    rng = np.random.default_rng(int(seed))
    order = [sections[int(index)] for index in rng.permutation(len(sections))]
    n_validation = max(1, int(round(len(sections) * SPLIT_FRACTIONS[1])))
    n_test = max(1, int(round(len(sections) * SPLIT_FRACTIONS[2])))
    n_train = len(sections) - n_validation - n_test
    if n_train < 1:
        raise ValueError("section_heldout needs at least one training section")
    assignment = {
        "train": set(order[:n_train]),
        "validation": set(order[n_train : n_train + n_validation]),
        "test": set(order[n_train + n_validation :]),
    }
    return {
        partition: sorted(
            graph_id
            for graph_id, section_id in section_by_graph.items()
            if section_id in section_ids
        )
        for partition, section_ids in assignment.items()
    }


def _validate_training_classes(
    train_candidates: list[GraphCandidate], num_classes: int, k_per_class: int
) -> None:
    """Every class needs enough training examples to seed its prototypes."""
    counts = Counter(int(item.label) for item in train_candidates)
    short = [index for index in range(num_classes) if counts[index] < k_per_class]
    if short:
        detail = ", ".join(f"class {index}: {counts[index]}" for index in short)
        raise ValueError(
            f"training split cannot seed {k_per_class} prototype(s) per class "
            f"({detail}); add more training examples or reduce "
            "model.prototypes.k_per_class"
        )


def _resolve_split(
    config: ProtoTRIM2Config,
    split: dict[str, list[str]] | None = None,
    bundle: DatasetBundle | None = None,
) -> SplitSpec:
    """Resolve the atomic run's split into a validated :class:`SplitSpec`.

    Explicit ``train_ids``/``test_ids`` inputs are mapped to the new schema for
    historical benchmark compatibility (test_ids becomes both validation and test).
    """
    dataset_name = config.dataset.name
    if split is not None:
        if isinstance(split, SplitSpec):
            return split
        origin = str(split.get("origin", "explicit")) if isinstance(split, dict) else "explicit"
        fold = split.get("fold") if isinstance(split, dict) else None
        fold_family = split.get("fold_family") if isinstance(split, dict) else None
        if "train" in split and "validation" in split and "test" in split:
            members = {
                "train": list(split["train"]),
                "validation": list(split["validation"]),
                "test": list(split["test"]),
            }
        elif "train_ids" in split and "test_ids" in split:
            members = {
                "train": list(split["train_ids"]),
                "validation": list(split["test_ids"]),
                "test": list(split["test_ids"]),
            }
        else:
            raise ValueError(
                "split must contain either 'train'/'validation'/'test' or 'train_ids'/'test_ids'"
            )
        if members["validation"] == members["test"]:
            # Historical two-way splits reuse test as validation; the SplitSpec
            # disjointness check must not reject them, so they are recorded
            # with an explicit origin instead.
            return SplitSpec(
                dataset=dataset_name,
                train=tuple(members["train"]),
                validation=tuple(members["test"]),
                test=tuple(members["test"]),
                origin=LEGACY_TRAIN_TEST,
                fold=fold,
                fold_family=fold_family,
                split_seed=split_generation_seed(config),
            )
        return SplitSpec.from_mapping(
            dataset_name,
            members,
            origin=origin,
            fold=fold,
            fold_family=fold_family,
            split_seed=split_generation_seed(config),
        )
    if bundle is None:
        bundle = load_dataset(config)
    seed = split_generation_seed(config)
    if config.dataset.split_policy == "section_heldout":
        members = _section_heldout_split(bundle, seed)
        return SplitSpec.from_mapping(
            dataset_name,
            members,
            origin="section_heldout",
            split_seed=seed,
        )
    members = _stratified_split(bundle, seed)
    return SplitSpec.from_mapping(
        dataset_name,
        members,
        origin="stratified_70_15_15",
        split_seed=seed,
    )


def _attach_graph_ids(candidates: list[GraphCandidate]) -> list[Data]:
    """Attach graph_id to each Data object for topology cache lookups."""
    data_list: list[Data] = []
    for item in candidates:
        data = item.data
        data.graph_id = item.graph_id
        data_list.append(data)
    return data_list


def prediction_metrics_from_records(records: Any) -> dict[str, Any]:
    """Prediction metrics from canonical records (no model involved)."""
    probabilities = torch.as_tensor(
        np.stack([r.probabilities for r in records.examples]), dtype=torch.float64
    )
    labels = torch.as_tensor(records.labels, dtype=torch.long)
    return prediction_metrics(probabilities, labels, records.num_classes)


def per_class_metrics_from_records(records: Any) -> dict[str, Any]:
    probabilities = torch.as_tensor(
        np.stack([r.probabilities for r in records.examples]), dtype=torch.float64
    )
    labels = torch.as_tensor(records.labels, dtype=torch.long)
    return per_class_metrics(probabilities, labels, records.num_classes)


def build_dataset_diagnostics(records: Any, bundle: DatasetBundle) -> dict[str, Any]:
    """Dataset-specific diagnostics, driven by what the bundle actually has."""
    supported = dataset_diagnostics_supported(bundle)
    if not supported:
        return {}
    diagnostics = spatial_diagnostics(
        records,
        subtype_labels=subtype_labels(bundle),
        noise_indices=noise_feature_indices(bundle),
    )
    if bundle.name == "spatial_niche_v4_clean":
        diagnostics["clean_relation_recovery"] = clean_spatial_diagnostics(records, bundle)
    return diagnostics


def _run_experiment_impl(
    config: ProtoTRIM2Config,
    split: dict[str, list[str]] | None = None,
    run_identifier: str | None = None,
    progress: bool | None = None,
    artifact_directory: Path | None = None,
) -> dict[str, Any]:
    """Run a single atomic ProtoTRIM2 experiment."""
    experiment_started = time.perf_counter()
    dataset_started = time.perf_counter()
    bundle = load_dataset(config)
    dataset_seconds = time.perf_counter() - dataset_started
    candidates = bundle.examples
    num_classes = bundle.num_classes
    input_dim = bundle.input_dim
    edge_dim = bundle.edge_dim

    resolved_split = _resolve_split(config, split, bundle)
    by_id = {item.graph_id: item for item in candidates}
    resolved_split.validate_against(set(by_id))
    missing = (
        set(resolved_split.train) | set(resolved_split.validation) | set(resolved_split.test)
    ) - set(by_id)
    if missing:
        raise ValueError(f"split contains unknown graph IDs: {sorted(missing)}")

    train_candidates = [by_id[gid] for gid in resolved_split.train]
    validation_candidates = [by_id[gid] for gid in resolved_split.validation]
    test_candidates = [by_id[gid] for gid in resolved_split.test]
    _validate_training_classes(
        train_candidates, num_classes, int(config.model.prototypes.k_per_class)
    )

    torch.manual_seed(config.training.seed)
    np.random.seed(config.training.seed)

    train_data = _attach_graph_ids(train_candidates)
    validation_data = _attach_graph_ids(validation_candidates)
    test_data = _attach_graph_ids(test_candidates)
    preprocessing_seconds = time.perf_counter() - dataset_started

    if config.run.kind == "encoder_linear_control":
        return _run_control(
            config,
            bundle,
            resolved_split,
            train_candidates,
            validation_candidates,
            test_candidates,
            train_data,
            validation_data,
            test_data,
        )

    model_initialization_started = time.perf_counter()
    model = ProtoTRIM2(
        input_dim=input_dim,
        num_classes=num_classes,
        edge_dim=edge_dim,
        config=config.model,
    )
    if artifact_directory is not None:
        model.set_selection_cache_dir(Path(artifact_directory) / "extras" / "selection_geometry")

    training_ids = {item.graph_id for item in train_candidates}
    model.initialize_prototypes(
        train_candidates,
        training_ids=training_ids,
        dataset_identity=json.dumps(bundle.metadata, sort_keys=True, default=str),
        split_identity=resolved_split.split_id,
    )
    model_initialization_seconds = time.perf_counter() - model_initialization_started

    trainer = ProtoTRIM2Trainer(model, config)

    started = time.perf_counter()
    result = trainer.train(
        train_data, validation_data, train_candidates, num_classes, progress=progress
    )
    wall_seconds = time.perf_counter() - started

    # Final development four-state panel on validation only.
    evaluation_started = time.perf_counter()
    model.eval()
    final_panel = evaluate_four_state_panel(model, validation_data, num_classes)

    # ---- THE single deterministic traversal of the test partition ----------
    # Every test example is evaluated exactly once here.  Metrics, dataset
    # diagnostics and reporting all consume these records; nothing downstream
    # re-runs the model, re-derives a mask or re-runs similarity.
    identity = describe_identity(config_to_dict(config), resolved_split, config.training.seed)
    a0_test_health = (
        A0MaskHealthAccumulator(
            stage="mm",
            epoch=result.stages[-1].best_epoch,
            partition="test",
        )
        if config.run.a0_diagnostics
        else None
    )
    records = collect_run_records(
        model,
        bundle,
        test_candidates,
        partition="test",
        run_id=run_identifier or run_id(config, split=split),
        split_id=resolved_split.split_id,
        experiment_signature=identity["experiment_signature"],
        training_seed=config.training.seed,
        batch_size=config.training.eval_batch_size,
        progress=progress,
        mask_health_observer=a0_test_health,
    )
    evaluation = {
        **prediction_metrics_from_records(records),
        **per_class_metrics_from_records(records),
    }
    if config.run.a0_diagnostics:
        evaluation["a0_ff_reference"] = evaluate_state(
            model, test_data, num_classes, ("full", "full")
        )

    dataset_diagnostics = build_dataset_diagnostics(records, bundle)
    metrics_payload = build_metrics_payload(
        records,
        supported=dataset_supports(bundle),
        dataset_diagnostics=dataset_diagnostics,
    )
    metrics_payload.update(
        {
            "model_family": "prototrim2",
            "model_semantics_version": config.model.semantics_version,
            "config_schema_version": int(config.schema_version),
            "artifact_schema_version": "six_step_v1.atomic.v1",
            "run_purpose": config.run.purpose,
        }
    )
    evaluation_seconds = time.perf_counter() - evaluation_started
    diagnostics_started = time.perf_counter()
    diagnostics = _final_diagnostics(model, bundle, test_candidates, test_data, records)
    diagnostics["dataset_specific"] = dataset_diagnostics
    diagnostics_seconds = time.perf_counter() - diagnostics_started

    # Serialize history per stage.
    history_serializable: list[dict[str, Any]] = []
    stage_histories: dict[str, list[dict[str, Any]]] = {}
    stage_panels: dict[str, dict[str, Any]] = {}
    for stage_result in result.stages:
        stage_rows = []
        for epoch_result in stage_result.history:
            stage_rows.append(
                {
                    "stage": stage_result.stage_id,
                    "epoch": epoch_result.epoch,
                    "train_loss": epoch_result.train_loss,
                    **epoch_result.metrics,
                }
            )
        stage_histories[stage_result.stage_id] = stage_rows
        history_serializable.extend(stage_rows)
        stage_panels[stage_result.stage_id] = {
            "entry": stage_result.entry_panel,
            "best": stage_result.best_panel,
            "exit": stage_result.exit_panel,
            "best_epoch": stage_result.best_epoch,
            "checkpoint_selection_status": stage_result.checkpoint_selection_status,
        }

    return {
        "run_kind": "prototrim",
        "experiment_signature": experiment_signature(config_to_dict(config)),
        "identity": describe_identity(
            config_to_dict(config), resolved_split, config.training.seed
        ),
        "model": model,
        "bundle": bundle,
        "candidates": candidates,
        "num_classes": num_classes,
        "input_dim": input_dim,
        "edge_dim": edge_dim,
        "split": resolved_split,
        "train_candidates": train_candidates,
        "validation_candidates": validation_candidates,
        "test_candidates": test_candidates,
        "history": history_serializable,
        "stage_histories": stage_histories,
        "stage_panels": stage_panels,
        "stages": result.stages,
        "final_panel": final_panel,
        "state": result.final_state,
        "bank": result.final_bank,
        "evaluation": evaluation,
        "diagnostics": diagnostics,
        "records": records,
        "metrics": metrics_payload,
        "wall_seconds": wall_seconds,
        "timing": {
            "dataset_load_seconds": dataset_seconds,
            "preprocessing_and_split_seconds": preprocessing_seconds,
            "model_and_initial_bank_seconds": model_initialization_seconds,
            "training_seconds": wall_seconds,
            "evaluation_and_record_seconds": evaluation_seconds,
            "diagnostics_seconds": diagnostics_seconds,
            "experiment_seconds": time.perf_counter() - experiment_started,
        },
        "selection_geometry": dict(model._selection_geometry_metadata),
        "architecture_events": [dict(event) for event in model.architecture_events],
        "a0_mask_health": {
            "validation_trajectory": list(result.a0_validation_mask_health),
            "test_final_mm": a0_test_health.to_payload(),
        }
        if a0_test_health is not None
        else None,
        "a0_training_stability": result.a0_training_stability,
    }


def run_experiment(
    config: ProtoTRIM2Config,
    split: dict[str, list[str]] | None = None,
    run_identifier: str | None = None,
    *,
    progress: bool | None = None,
    cpu_threads: int | None = None,
    artifact_directory: Path | None = None,
) -> dict[str, Any]:
    """Run atomically with strict deterministic algorithms scoped to this call."""
    if cpu_threads is not None and int(cpu_threads) < 1:
        raise ValueError(f"cpu_threads must be >= 1, got {cpu_threads}")
    deterministic_enabled = torch.are_deterministic_algorithms_enabled()
    deterministic_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_threads = torch.get_num_threads()
    try:
        if cpu_threads is not None and int(cpu_threads) != previous_threads:
            torch.set_num_threads(int(cpu_threads))
        torch.use_deterministic_algorithms(True, warn_only=False)
        return _run_experiment_impl(
            config,
            split=split,
            run_identifier=run_identifier,
            progress=progress,
            artifact_directory=artifact_directory,
        )
    finally:
        torch.use_deterministic_algorithms(
            deterministic_enabled, warn_only=deterministic_warn_only
        )
        if cpu_threads is not None and torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)


def dataset_niches(bundle: DatasetBundle) -> tuple[str, ...] | None:
    """Sorted niche axis for example coverage, or None when the dataset has none."""
    values = {
        meta.get("niche")
        for meta in bundle.example_metadata.values()
        if meta.get("niche") is not None
    }
    return tuple(sorted(str(value) for value in values)) or None


def _deterministic_predictions(
    model: ProtoTRIM2, candidates: list[GraphCandidate]
) -> dict[str, dict[str, Any]]:
    """Final-checkpoint predictions for a candidate list.

    Uses the canonical deterministic forward with the already-restored model
    and prototype bank.  No new inference rule, no gradient, no effect on any
    metric: the result feeds figures only.
    """
    if not candidates:
        return {}
    model.eval()
    data = _attach_graph_ids(candidates)
    with torch.no_grad():
        batch = model._batchify_eval(data).to(model.device)
        output = model.forward_detailed(batch, deterministic=True)
        predicted = output["prediction"].probabilities.argmax(dim=-1).cpu()
        labels = batch.y.long().cpu()
    return {
        item.graph_id: {
            "predicted_label": int(predicted[index]),
            "true_label": int(labels[index]),
            "correct": bool(int(predicted[index]) == int(labels[index])),
        }
        for index, item in enumerate(candidates)
    }


def _slide_payload(result: dict[str, Any], bundle: DatasetBundle) -> dict[str, Any] | None:
    """Whole-slide reporting payload, or None for non-spatial datasets."""
    if not bundle.has_slide:
        return None
    model = result["model"]
    predictions: dict[str, dict[str, Any]] = {}
    splits: dict[str, str] = {}
    # Train/validation have no records; the test split reuses the canonical
    # RunRecords traversal instead of running the model a second time.
    for name in ("train", "validation"):
        candidates = result[f"{name}_candidates"]
        predictions.update(_deterministic_predictions(model, candidates))
        splits.update({item.graph_id: name for item in candidates})
    for example in result["records"].examples:
        predictions[example.graph_id] = {
            "predicted_label": int(example.predicted_label),
            "true_label": int(example.true_label),
            "correct": bool(example.correct),
        }
    splits.update({item.graph_id: "test" for item in result["test_candidates"]})
    return {
        "global_nodes": bundle.global_nodes,
        "predictions": predictions,
        "splits": splits,
        "num_classes": bundle.num_classes,
        "data_hash": bundle.metadata.get("data_hash"),
    }


def _final_diagnostics(
    model: ProtoTRIM2,
    bundle: DatasetBundle,
    test_candidates: list[GraphCandidate],
    test_data: list[Data],
    records: Any,
) -> dict[str, Any]:
    """Canonical rationale and prototype diagnostics at the final checkpoint."""
    diagnostics: dict[str, Any] = {}
    try:
        diagnostics["rationale"] = rationale_report(model, bundle, test_candidates, test_data)
    except Exception as exc:  # a diagnostic must never invalidate a trained model
        diagnostics["rationale"] = {"status": "unavailable", "reason": str(exc)}
    try:
        diagnostics["prototypes"] = prototype_report(model, bundle, records)
    except Exception as exc:
        diagnostics["prototypes"] = {"status": "unavailable", "reason": str(exc)}
    return diagnostics


def _run_control(
    config: ProtoTRIM2Config,
    bundle: DatasetBundle,
    resolved_split: SplitSpec,
    train_candidates: list[GraphCandidate],
    validation_candidates: list[GraphCandidate],
    test_candidates: list[GraphCandidate],
    train_data: list[Data],
    validation_data: list[Data],
    test_data: list[Data],
) -> dict[str, Any]:
    """Run the explicitly labelled encoder + linear-head capacity control.

    This is NOT ProtoTRIM.  It shares the dataset, split, optimizer policy and
    evaluation procedure so that its accuracy bounds what the shared encoder
    can express, and nothing else.
    """
    control = EncoderLinearControl(
        input_dim=bundle.input_dim,
        num_classes=bundle.num_classes,
        edge_dim=bundle.edge_dim,
        config=config.model,
    )
    started = time.perf_counter()
    history, state, best_epoch = train_control(
        control, config, train_data, validation_data, bundle.num_classes
    )
    selected_epoch, selection_status = select_stage_epoch_with_status(
        history,
        {
            "predictive_metric": "validation_balanced_accuracy",
            "selection_metric": "validation_ce",
            "predictive_mode": "max",
            "selection_mode": "min",
            "predictive_tolerance": 0.0,
        },
    )
    if selected_epoch != best_epoch:
        raise RuntimeError("encoder-linear control checkpoint selection was inconsistent")
    wall_seconds = time.perf_counter() - started
    evaluation = control.evaluate(test_data, bundle.num_classes)
    return {
        "run_kind": "encoder_linear_control",
        "experiment_signature": experiment_signature(config_to_dict(config)),
        "identity": describe_identity(
            config_to_dict(config), resolved_split, config.training.seed
        ),
        "model": control,
        "bundle": bundle,
        "candidates": bundle.examples,
        "num_classes": bundle.num_classes,
        "input_dim": bundle.input_dim,
        "edge_dim": bundle.edge_dim,
        "split": resolved_split,
        "train_candidates": train_candidates,
        "validation_candidates": validation_candidates,
        "test_candidates": test_candidates,
        "history": history,
        "stage_histories": {"control": history},
        "stage_panels": {
            "control": {
                "best_epoch": best_epoch,
                "checkpoint_selection_status": selection_status,
            }
        },
        "stages": (),
        "final_panel": {"CONTROL": control.evaluate(validation_data, bundle.num_classes)},
        "state": state,
        "bank": {
            "algorithm": "none",
            "num_classes": bundle.num_classes,
            "k_per_class": 0,
            "slots": [],
            "history": [],
            "note": "encoder_linear_control has no prototypes",
        },
        "evaluation": evaluation,
        "diagnostics": {
            "rationale": {
                "status": "unavailable",
                "reason": "encoder_linear_control has no rationale",
            },
            "prototypes": {
                "status": "unavailable",
                "reason": "encoder_linear_control has no prototypes",
            },
        },
        # The capacity control is NOT ProtoTRIM: it has no rationale and no
        # prototypes, so the prototype-structure headline family does not
        # apply.  Its metrics block records that explicitly rather than
        # emitting fabricated zeros.
        "records": None,
        "metrics": _control_metrics_payload(config, bundle, resolved_split, evaluation),
        "wall_seconds": wall_seconds,
    }


def _control_metrics_payload(
    config: ProtoTRIM2Config,
    bundle: DatasetBundle,
    split: SplitSpec,
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    """Headline block for the capacity control, with prototype metrics null."""

    def _na(reason: str) -> dict[str, Any]:
        return {"value": None, "n": 0, "n_defined": 0, "n_undefined": 0, "reason": reason}

    no_prototypes = _na("encoder_linear_control has no prototypes")
    no_rationale = _na("encoder_linear_control has no rationale")
    return {
        "schema_version": "prototrim2.metrics.v1",
        "run_kind": "encoder_linear_control",
        "run_id": None,
        "split_id": split.split_id,
        "experiment_signature": experiment_signature(config_to_dict(config)),
        "training_seed": int(config.training.seed),
        "dataset": bundle.name,
        "task": bundle.task,
        "partition": "test",
        "n_examples": len(split.test),
        "headline": {
            "accuracy": {
                "value": float(evaluation["accuracy"]),
                "n": len(split.test),
                "n_defined": len(split.test),
                "n_undefined": 0,
            },
            "balanced_accuracy": {
                "value": float(evaluation["balanced_accuracy"]),
                "n": len(split.test),
                "n_defined": len(split.test),
                "n_undefined": 0,
            },
            "motif_auc": {role: dict(no_rationale) for role in ("instance", "prototype")},
            "retention": {
                role: {"structural": dict(no_rationale), "feature": dict(no_rationale)}
                for role in ("instance", "prototype")
            },
            "prototype_coverage": dict(no_prototypes),
            "prototype_structure": {
                "representation_diversity": dict(no_prototypes),
                "usage_balance": dict(no_prototypes),
            },
        },
        "diagnostics": {},
        "dataset_diagnostics": {},
    }


def run_and_save(
    config: ProtoTRIM2Config,
    split: dict[str, list[str]] | None = None,
    *,
    progress: bool | None = None,
    cpu_threads: int | None = None,
) -> Path:
    """Run one atomic experiment and atomically save all artifacts."""
    atomic_started = time.perf_counter()
    if cpu_threads is not None and int(cpu_threads) < 1:
        raise ValueError(f"cpu_threads must be >= 1, got {cpu_threads}")
    effective_cpu_threads = int(cpu_threads or torch.get_num_threads())
    run = ProtoTRIM2Run(
        root=config.outputs.root,
        dataset=config.dataset.name,
        run_id=run_id(config, split=split),
        reporting_enabled=config.reporting.enabled,
        a0_diagnostics_enabled=config.run.a0_diagnostics,
    )
    run.create()
    run.write_config(config)

    target_device = config.training.device
    if target_device == "auto":
        target_device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(target_device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:
        result = run_experiment(
            config,
            split=split,
            run_identifier=run.run_id,
            progress=progress,
            cpu_threads=cpu_threads,
            artifact_directory=run.incomplete_dir,
        )
    except Exception as exc:
        run.record_failure(str(exc))
        raise

    artifact_write_started = time.perf_counter()
    bundle: DatasetBundle = result["bundle"]
    run.write_checkpoint(result["state"])
    run.write_bank(result["bank"])
    run.write_history(result["history"])
    run.write_evaluation(result["evaluation"])
    run.write_split_ids(result["split"].to_payload())
    run.write_metrics(result["metrics"])
    run.write_selection_geometry(result.get("selection_geometry", {}))
    run.write_architecture_events(result.get("architecture_events", []))
    run.write_example_records(
        records_to_payload(result["records"])
        if result["records"] is not None
        else {
            "schema_version": "prototrim2.six_step_v1.records.v2",
            "run_kind": result["run_kind"],
            "examples": [],
            "prototypes": [],
            "reason": "encoder_linear_control produces no prototype records",
        }
    )
    run.write_stage_panels(result["stage_panels"])
    run.write_final_panel(result["final_panel"])
    run.write_mask_summary(_mask_summary(result["final_panel"]))
    dataset_metadata = _dataset_metadata(bundle, result["split"])
    run.write_dataset_metadata(dataset_metadata)
    run.write_diagnostics(result["diagnostics"])
    if config.run.a0_diagnostics:
        if result.get("a0_mask_health") is None or result.get("a0_training_stability") is None:
            run.record_failure("A0 diagnostics were enabled but their artifacts are unavailable")
            raise RuntimeError("A0 diagnostics were enabled but their artifacts are unavailable")
        run.write_a0_diagnostics(
            result["a0_mask_health"], result["a0_training_stability"]
        )

    reporting_manifest: dict[str, Any] | None = None
    coverage: dict[str, Any] | None = None
    if config.reporting.enabled:
        if result["run_kind"] != "prototrim":
            run.record_failure("reporting is only defined for the prototrim run kind")
            raise RuntimeError("reporting is only defined for the prototrim run kind")
        try:
            reporting_manifest = write_run_reporting(
                run.incomplete_dir,
                run_id=run.run_id,
                dataset_name=config.dataset.name,
                model=result["model"],
                test_candidates=result["test_candidates"],
                bank=result["bank"],
                bundle=bundle,
                records=result["records"],
                stage_id="final",
                checkpoint_epoch=result["stages"][-1].best_epoch if result["stages"] else 0,
                niches=dataset_niches(bundle),
                slide=_slide_payload(result, bundle),
                reporting_source="train",
                clean_spatial=(
                    result["diagnostics"].get("dataset_specific", {}).get(
                        "clean_relation_recovery"
                    )
                ),
            )
        except Exception as exc:
            run.record_failure(f"reporting failed: {exc}")
            raise

    model_device = result["model"].device
    if model_device.type == "cuda":
        torch.cuda.synchronize(model_device)
        peak_allocated = torch.cuda.max_memory_allocated(model_device) / 1024**2
        peak_reserved = torch.cuda.max_memory_reserved(model_device) / 1024**2
    else:
        peak_allocated = peak_reserved = None
    train_nodes = [int(item.data.num_nodes) for item in result["train_candidates"]]
    train_arcs = [int(item.data.edge_index.size(1)) for item in result["train_candidates"]]
    batch_nodes = [
        int(
            sum(
                int(item.data.num_nodes)
                for item in result["train_candidates"][: config.training.batch_size]
            )
        )
    ]
    timing_payload = {
        **result.get("timing", {}),
        "artifact_write_seconds": time.perf_counter() - artifact_write_started,
        "atomic_wall_seconds_before_finalize": time.perf_counter() - atomic_started,
        "peak_cpu_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0,
        "peak_gpu_allocated_mb": peak_allocated,
        "peak_gpu_reserved_mb": peak_reserved,
        "actual_counts": {
            "train_examples": len(result["train_candidates"]),
            "train_nodes": sum(train_nodes),
            "train_directed_arcs": sum(train_arcs),
            "train_unique_edges": sum(value // 2 for value in train_arcs),
            "max_nodes_per_example": max(train_nodes, default=0),
            "max_directed_arcs_per_example": max(train_arcs, default=0),
            "first_batch_nodes": batch_nodes[0] if batch_nodes else 0,
            "prototype_comparisons_per_epoch": (
                int(config.training.iterations_per_epoch)
                * min(int(config.training.batch_size), len(result["train_candidates"]))
                * int(config.model.prototypes.k_per_class)
                * int(result["num_classes"])
            ),
        },
    }
    run.write_timing(timing_payload)

    manifest = {
        "run_id": run.run_id,
        "status": "complete",
        "source": source_identity(),
        "model_family": "prototrim2",
        "model_semantics_version": config.model.semantics_version,
        "config_schema_version": int(config.schema_version),
        "artifact_schema_version": "six_step_v1.atomic.v1",
        "run_purpose": config.run.purpose,
        "run_kind": result["run_kind"],
        "dataset": config.dataset.name,
        "task": config.model.task,
        "protocol": "atomic_single_split",
        "checkpoint_rule": "per_stage_best",
        "stage_sequence": [s.stage_id for s in config.training.stages],
        "split": result["split"].to_payload(),
        "split_id": result["split"].split_id,
        "experiment_signature": result["experiment_signature"],
        "training_seed": int(config.training.seed),
        "execution": {"torch_num_threads": effective_cpu_threads},
        "dataset_metadata": bundle.metadata,
        "test_evaluations": 1,
        "reporting": {"enabled": config.reporting.enabled},
        "a0_diagnostics_enabled": bool(config.run.a0_diagnostics),
        "selection_geometry": result.get("selection_geometry", {}),
        "architecture_events": result.get("architecture_events", []),
    }
    summary = build_summary(
        run_id=run.run_id,
        run_kind=result["run_kind"],
        task=config.model.task,
        dataset_name=config.dataset.name,
        stages=manifest["stage_sequence"],
        wall_seconds=result["wall_seconds"],
        evaluation=result["evaluation"],
        final_panel=result["final_panel"],
        diagnostics=result["diagnostics"],
        dataset_metadata=dataset_metadata,
        split=result["split"].to_payload(),
        reporting_enabled=config.reporting.enabled,
        coverage=coverage,
        reporting_manifest=reporting_manifest,
    )
    summary["macro_f1_audit"] = {
        "prediction_per_class_test": macro_f1_block(
            prediction_counts_from_confusion(result["evaluation"]["confusion_matrix"])
        ),
        "structural_per_class_test": structural_macro_f1_audit(result["records"]),
        "legacy_fields_unchanged": True,
    }
    summary["model_family"] = manifest["model_family"]
    summary["model_semantics_version"] = manifest["model_semantics_version"]
    summary["config_schema_version"] = manifest["config_schema_version"]
    summary["artifact_schema_version"] = manifest["artifact_schema_version"]
    summary["run_purpose"] = manifest["run_purpose"]
    summary["selection_geometry"] = result.get("selection_geometry", {})
    summary["efficiency"] = {
        key: timing_payload[key]
        for key in (
            "training_seconds",
            "evaluation_and_record_seconds",
            "artifact_write_seconds",
            "peak_cpu_rss_mb",
            "peak_gpu_allocated_mb",
            "peak_gpu_reserved_mb",
        )
        if key in timing_payload
    }

    final_dir = run.finalize(manifest, summary)
    return final_dir


def _dataset_metadata(bundle: DatasetBundle, split: SplitSpec) -> dict[str, Any]:
    _, merges = split_strata(bundle)
    strata: dict[str, dict[str, int]] = {}
    for name in ("train", "validation", "test"):
        ids = split.members(name)
        counts: dict[str, int] = {}
        for graph_id in ids:
            key = bundle.stratum(graph_id)
            counts[key] = counts.get(key, 0) + 1
        strata[name] = dict(sorted(counts.items()))
    return {
        "name": bundle.name,
        "task": bundle.task,
        "num_examples": len(bundle.examples),
        "num_classes": bundle.num_classes,
        "input_dim": bundle.input_dim,
        "edge_dim": bundle.edge_dim,
        "has_ground_truth": bundle.has_truth,
        "metadata": bundle.metadata,
        "split_strata": strata,
        "merged_strata": dict(sorted(merges.items())),
    }


def _mask_summary(final_panel: dict[str, dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for state, metrics in final_panel.items():
        summary[state] = {
            "instance_rho_p": metrics.get("instance_rho_p", float("nan")),
            "prototype_rho_p": metrics.get("prototype_rho_p", float("nan")),
            "instance_fallback_rate": metrics.get("instance_fallback_rate", 0.0),
            "prototype_fallback_rate": metrics.get("prototype_fallback_rate", 0.0),
            "instance_target_isolated_rate": metrics.get("instance_target_isolated_rate"),
            "prototype_target_isolated_rate": metrics.get("prototype_target_isolated_rate"),
        }
    return summary
