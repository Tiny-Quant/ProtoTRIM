"""Canonical evaluation records for ProtoTRIM.

One deterministic traversal of a partition produces one :class:`RunRecords`
object containing everything any downstream consumer needs.  The invariant is

    each example is evaluated exactly once,

not that the whole partition fits in a single ``forward_detailed`` call: the
traversal is batched deterministically and the batches are concatenated.

After collection, **no** downstream consumer may rerun the model, re-derive a
mask, re-run similarity, choose a new threshold, alter prototype parents or
redefine predictions.  Metrics, dataset-specific diagnostics and reporting all
read these records.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

#: Default deterministic traversal batch size.
DEFAULT_EVAL_BATCH_SIZE = 64


@dataclass(frozen=True)
class RoleRecord:
    """One role's rationale for one evaluated unit.

    ``edge_*`` arrays are indexed by **unique undirected edge** in the
    canonical ``EdgeTopology`` order, never by directed arc.  ``None`` means
    the corresponding mask is inactive for this role, which is distinct from
    an all-zero mask.
    """

    role: str  # "instance" | "prototype"
    role_state: str  # "full" | "learned"  (structural)
    feature_state: str  # "full" | "learned"
    num_edges: int
    num_features: int
    edge_probabilities: np.ndarray | None = None  # [U] float
    edge_hard: np.ndarray | None = None  # [U] bool
    edge_truth: np.ndarray | None = None  # [U] bool, or None
    feature_probabilities: np.ndarray | None = None  # [F] float
    feature_hard: np.ndarray | None = None  # [F] bool
    feature_expected_l0: float | None = None
    feature_names: tuple[str, ...] | None = None
    feature_selected_count: int | None = None
    feature_retained_fraction: float | None = None
    target_isolated: bool | None = None  # node task only
    #: [E_dir] directed-arc -> unique-edge id, so a consumer can expand the
    #: unique-edge arrays back onto arcs for rendering without re-deriving the
    #: topology from the model.
    arc_uid: np.ndarray | None = None

    @property
    def structural_active(self) -> bool:
        return self.role_state == "learned" and self.edge_hard is not None

    @property
    def feature_active(self) -> bool:
        return self.feature_state == "learned" and self.feature_hard is not None

    @property
    def has_edge_truth(self) -> bool:
        return self.edge_truth is not None and self.edge_truth.size > 0


@dataclass(frozen=True)
class ExampleRecord:
    """One evaluated example: prediction chain plus its instance rationale."""

    graph_id: str
    true_label: int
    predicted_label: int
    class_scores: np.ndarray  # [C]
    probabilities: np.ndarray  # [C]
    similarities: np.ndarray  # [C, K]
    attribution: np.ndarray  # [C, K]
    weights: np.ndarray  # [C, K]
    assigned_slot: int  # k*_i = argmax_k attribution[true_label, k]
    instance: RoleRecord
    stratum: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    pair_prototype: RoleRecord | None = None
    pair_slot_id: str | None = None
    pair_parent_graph_id: str | None = None

    @property
    def correct(self) -> bool:
        return int(self.predicted_label) == int(self.true_label)


@dataclass(frozen=True)
class PrototypeRecord:
    """One prototype slot: identity, representation and its own rationale."""

    slot_id: str
    class_index: int
    slot_index: int
    parent_graph_id: str
    readout: np.ndarray  # [D] pooled prototype representation
    rationale: RoleRecord
    source_graph_id: str | None = None
    target_node_id: int | None = None
    specialization_label: str | None = None
    specialization_source: str | None = None


@dataclass(frozen=True)
class RunRecords:
    """Everything the metric and diagnostic layers need from one traversal."""

    run_id: str
    split_id: str
    experiment_signature: str
    training_seed: int
    dataset: str
    task: str
    partition: str
    state: tuple[str, str]
    feature_state: tuple[str, str]
    num_classes: int
    k_per_class: int
    examples: tuple[ExampleRecord, ...]
    prototypes: tuple[PrototypeRecord, ...]
    num_forward_batches: int = 0
    model_semantics_version: str = "six_step_v1"

    def __post_init__(self) -> None:
        ids = [record.graph_id for record in self.examples]
        if len(set(ids)) != len(ids):
            raise ValueError(
                "each example must be evaluated exactly once; duplicate "
                f"graph_ids: {sorted({i for i in ids if ids.count(i) > 1})[:5]}"
            )

    @property
    def labels(self) -> np.ndarray:
        return np.asarray([r.true_label for r in self.examples], dtype=np.int64)

    @property
    def predictions(self) -> np.ndarray:
        return np.asarray([r.predicted_label for r in self.examples], dtype=np.int64)

    @property
    def assigned_slots(self) -> np.ndarray:
        return np.asarray([r.assigned_slot for r in self.examples], dtype=np.int64)

    def slot_classes(self) -> np.ndarray:
        return np.asarray([p.class_index for p in self.prototypes], dtype=np.int64)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def _array_to_payload(array: np.ndarray | None) -> list | None:
    return None if array is None else np.asarray(array).tolist()


def _role_to_payload(role: RoleRecord) -> dict[str, Any]:
    return {
        "role": role.role,
        "role_state": role.role_state,
        "feature_state": role.feature_state,
        "num_edges": int(role.num_edges),
        "num_features": int(role.num_features),
        "edge_probabilities": _array_to_payload(role.edge_probabilities),
        "edge_hard": _array_to_payload(role.edge_hard),
        "edge_truth": _array_to_payload(role.edge_truth),
        "feature_probabilities": _array_to_payload(role.feature_probabilities),
        "feature_hard": _array_to_payload(role.feature_hard),
        "feature_expected_l0": role.feature_expected_l0,
        "feature_names": None if role.feature_names is None else list(role.feature_names),
        "feature_selected_count": role.feature_selected_count,
        "feature_retained_fraction": role.feature_retained_fraction,
        "target_isolated": role.target_isolated,
        "arc_uid": _array_to_payload(role.arc_uid),
    }


def _role_from_payload(payload: dict[str, Any]) -> RoleRecord:
    def _arr(key: str, dtype) -> np.ndarray | None:
        value = payload.get(key)
        return None if value is None else np.asarray(value, dtype=dtype)

    return RoleRecord(
        role=str(payload["role"]),
        role_state=str(payload["role_state"]),
        feature_state=str(payload["feature_state"]),
        num_edges=int(payload["num_edges"]),
        num_features=int(payload["num_features"]),
        edge_probabilities=_arr("edge_probabilities", np.float64),
        edge_hard=_arr("edge_hard", bool),
        edge_truth=_arr("edge_truth", bool),
        feature_probabilities=_arr("feature_probabilities", np.float64),
        feature_hard=_arr("feature_hard", bool),
        feature_expected_l0=payload.get("feature_expected_l0"),
        feature_names=(
            None if payload.get("feature_names") is None else tuple(payload["feature_names"])
        ),
        feature_selected_count=payload.get("feature_selected_count"),
        feature_retained_fraction=payload.get("feature_retained_fraction"),
        target_isolated=payload.get("target_isolated"),
        arc_uid=_arr("arc_uid", np.int64),
    )


def records_to_payload(records: RunRecords) -> dict[str, Any]:
    """JSON-serializable payload; round-trips exactly through numpy lists."""
    return {
        "schema_version": "prototrim2.six_step_v1.records.v2",
        "model_semantics_version": records.model_semantics_version,
        "run_id": records.run_id,
        "split_id": records.split_id,
        "experiment_signature": records.experiment_signature,
        "training_seed": int(records.training_seed),
        "dataset": records.dataset,
        "task": records.task,
        "partition": records.partition,
        "state": list(records.state),
        "feature_state": list(records.feature_state),
        "num_classes": int(records.num_classes),
        "k_per_class": int(records.k_per_class),
        "num_forward_batches": int(records.num_forward_batches),
        "examples": [
            {
                "graph_id": r.graph_id,
                "true_label": int(r.true_label),
                "predicted_label": int(r.predicted_label),
                "class_scores": _array_to_payload(r.class_scores),
                "probabilities": _array_to_payload(r.probabilities),
                "similarities": _array_to_payload(r.similarities),
                "attribution": _array_to_payload(r.attribution),
                "weights": _array_to_payload(r.weights),
                "assigned_slot": int(r.assigned_slot),
                "instance": _role_to_payload(r.instance),
                "stratum": r.stratum,
                "metadata": dict(r.metadata),
                "pair_prototype": (
                    None if r.pair_prototype is None else _role_to_payload(r.pair_prototype)
                ),
                "pair_slot_id": r.pair_slot_id,
                "pair_parent_graph_id": r.pair_parent_graph_id,
            }
            for r in records.examples
        ],
        "prototypes": [
            {
                "slot_id": p.slot_id,
                "class_index": int(p.class_index),
                "slot_index": int(p.slot_index),
                "parent_graph_id": p.parent_graph_id,
                "source_graph_id": p.source_graph_id,
                "target_node_id": p.target_node_id,
                "readout": _array_to_payload(p.readout),
                "rationale": _role_to_payload(p.rationale),
                "specialization_label": p.specialization_label,
                "specialization_source": p.specialization_source,
            }
            for p in records.prototypes
        ],
    }


def records_from_payload(payload: dict[str, Any]) -> RunRecords:
    """Rebuild records from disk so metrics can be recomputed offline."""
    if payload.get("schema_version") != "prototrim2.six_step_v1.records.v2":
        raise ValueError("record payload is not a six_step_v1 records.v2 artifact")
    return RunRecords(
        run_id=str(payload["run_id"]),
        split_id=str(payload["split_id"]),
        experiment_signature=str(payload["experiment_signature"]),
        training_seed=int(payload["training_seed"]),
        dataset=str(payload["dataset"]),
        task=str(payload["task"]),
        partition=str(payload["partition"]),
        state=tuple(payload["state"]),
        feature_state=tuple(payload["feature_state"]),
        num_classes=int(payload["num_classes"]),
        k_per_class=int(payload["k_per_class"]),
        num_forward_batches=int(payload.get("num_forward_batches", 0)),
        model_semantics_version=str(payload["model_semantics_version"]),
        examples=tuple(
            ExampleRecord(
                graph_id=str(item["graph_id"]),
                true_label=int(item["true_label"]),
                predicted_label=int(item["predicted_label"]),
                class_scores=np.asarray(item["class_scores"], dtype=np.float64),
                probabilities=np.asarray(item["probabilities"], dtype=np.float64),
                similarities=np.asarray(item["similarities"], dtype=np.float64),
                attribution=np.asarray(item["attribution"], dtype=np.float64),
                weights=np.asarray(item["weights"], dtype=np.float64),
                assigned_slot=int(item["assigned_slot"]),
                instance=_role_from_payload(item["instance"]),
                stratum=item.get("stratum"),
                metadata=dict(item.get("metadata", {})),
                pair_prototype=(
                    None
                    if item.get("pair_prototype") is None
                    else _role_from_payload(item["pair_prototype"])
                ),
                pair_slot_id=item.get("pair_slot_id"),
                pair_parent_graph_id=item.get("pair_parent_graph_id"),
            )
            for item in payload["examples"]
        ),
        prototypes=tuple(
            PrototypeRecord(
                slot_id=str(item["slot_id"]),
                class_index=int(item["class_index"]),
                slot_index=int(item["slot_index"]),
                parent_graph_id=str(item["parent_graph_id"]),
                source_graph_id=item.get("source_graph_id"),
                target_node_id=item.get("target_node_id"),
                specialization_label=item.get("specialization_label"),
                specialization_source=item.get("specialization_source"),
                readout=np.asarray(item["readout"], dtype=np.float64),
                rationale=_role_from_payload(item["rationale"]),
            )
            for item in payload["prototypes"]
        ),
    )


# ---------------------------------------------------------------------------
# Collection: ONE deterministic traversal
# ---------------------------------------------------------------------------


def role_unique_edges(
    output: dict[str, Any], graph_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique-edge probabilities, hard decisions and arc->uid map for one unit."""
    topology = output["topo"]
    count = int(topology.uid_counts[graph_index])
    probabilities = output["p"][graph_index, :count].detach().cpu().numpy()
    hard = output["b"][graph_index, :count].detach().cpu().numpy().astype(bool)
    positions = torch.nonzero(topology.arc_graph == graph_index, as_tuple=False).flatten()
    arc_uid = topology.arc_uid[positions].detach().cpu().numpy().astype(np.int64)
    return probabilities, hard, arc_uid


def collapse_arc_truth(arc_truth: np.ndarray, arc_uid: np.ndarray, num_unique: int) -> np.ndarray:
    """Collapse per-arc ground truth onto unique undirected edges.

    The rationale variable is the unique undirected edge and both reciprocal
    PyG arcs share one probability, so arc-level truth must be **reduced** by
    OR, never duplicated.
    """
    unique = np.zeros(int(num_unique), dtype=bool)
    for position, uid in enumerate(arc_uid):
        if position < arc_truth.shape[0] and arc_truth[position]:
            unique[int(uid)] = True
    return unique


def _build_role_record(
    *,
    role: str,
    role_state: str,
    feature_state: str,
    mask_output: dict[str, Any] | None,
    index: int,
    num_features: int,
    arc_truth: np.ndarray | None,
    feature_names: tuple[str, ...] | None = None,
) -> RoleRecord:
    """Materialise one role's rationale from the production mask outputs."""
    probabilities = hard = truth = arcs = None
    num_edges = 0
    target_isolated = None

    if mask_output is not None and mask_output.get("active"):
        probabilities, hard, arc_uid = role_unique_edges(mask_output, index)
        arcs = arc_uid
        num_edges = int(probabilities.shape[0])
        if arc_truth is not None:
            truth = collapse_arc_truth(arc_truth, arc_uid, num_edges)
        isolated = mask_output.get("target_isolated_by_example")
        if isolated is not None:
            target_isolated = bool(isolated[index])

    feature_probabilities = feature_hard = None
    feature_expected_l0 = None
    feature_selected_count = None
    feature_retained_fraction = None
    if mask_output is not None:
        feature = mask_output.get("feature")
        if feature is not None:
            feature_probabilities = feature.nonzero_probabilities[index].detach().cpu().numpy()
            feature_hard = (
                feature.hard_deterministic_gates[index].detach().cpu().numpy().astype(bool)
            )
            feature_expected_l0 = float(feature.expected_l0[index].detach().cpu())
            feature_selected_count = int(feature_hard.sum())
            feature_retained_fraction = float(feature_selected_count) / max(num_features, 1)

    return RoleRecord(
        role=role,
        role_state=role_state,
        feature_state=feature_state,
        num_edges=num_edges,
        num_features=int(num_features),
        edge_probabilities=probabilities,
        edge_hard=hard,
        edge_truth=truth,
        feature_probabilities=feature_probabilities,
        feature_hard=feature_hard,
        feature_expected_l0=feature_expected_l0,
        feature_names=feature_names if feature_hard is not None else None,
        feature_selected_count=feature_selected_count,
        feature_retained_fraction=feature_retained_fraction,
        target_isolated=target_isolated,
        arc_uid=arcs,
    )


def collect_run_records(
    model: Any,
    bundle: Any,
    candidates: list[Any],
    *,
    partition: str,
    run_id: str,
    split_id: str,
    experiment_signature: str,
    training_seed: int,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    progress: bool | None = None,
    mask_health_observer: Any | None = None,
) -> RunRecords:
    """Traverse ``candidates`` once, deterministically, and build records.

    The traversal is batched; batches are contiguous slices of the given order,
    so the partition is covered exactly once with no example repeated or
    skipped.  The prototype rationale is identical for every batch (it depends
    only on the bank and the model state), so it is taken from the first batch
    and asserted stable.

    This is the **only** place the model is evaluated on the partition.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    model.eval()
    stage = getattr(model, "_active_stage", None)
    state = ("full", "full") if stage is None else (stage.instance_mask, stage.prototype_mask)
    feature_state = tuple(
        "learned" if model.feature_selection_enabled and role_state == "learned" else "full"
        for role_state in state
    )

    truth = getattr(bundle, "truth", {}) or {}
    example_metadata = getattr(bundle, "example_metadata", {}) or {}
    strata = getattr(bundle, "strata", {}) or {}
    num_features = int(getattr(model, "input_dim", 0))
    feature_names = tuple(getattr(bundle, "metadata", {}).get("gene_names", ())) or None

    examples: list[ExampleRecord] = []
    prototypes: tuple[PrototypeRecord, ...] | None = None
    batches = 0
    num_batches = math.ceil(len(candidates) / batch_size)
    show_progress = bool(sys.stderr.isatty()) if progress is None else bool(progress)
    traversal = tqdm(
        total=num_batches,
        desc=f"test {partition}",
        unit="batch",
        disable=not show_progress or partition != "test" or num_batches <= 1,
        leave=False,
    )

    try:
        for start in range(0, len(candidates), batch_size):
            chunk = candidates[start : start + batch_size]
            data = []
            for item in chunk:
                payload = item.data
                payload.graph_id = item.graph_id
                data.append(payload)
            batch = model._batchify_eval(data).to(model.device)

            with torch.no_grad():
                detailed = model.forward_detailed(batch, state=state, deterministic=True)
            batches += 1
            if mask_health_observer is not None:
                mask_health_observer.observe(
                    detailed["mask_outputs"],
                    batch.y,
                    model.bank.slots,
                    instance_ids=list(batch.graph_id),
                )

            if detailed.get("exclusion_mask") is not None:
                raise RuntimeError(
                    "self-match exclusion is training-only; evaluation must use "
                    "every prototype slot"
                )

            prediction = detailed["prediction"]
            scores = prediction.class_scores.detach().cpu().numpy()
            probabilities = prediction.probabilities.detach().cpu().numpy()
            attribution = prediction.attribution.detach().cpu().numpy()
            weights_tensor = prediction.weights.detach().cpu()
            similarities = detailed["similarities"].detach().cpu().numpy()
            labels = batch.y.long().detach().cpu().numpy()
            predicted = prediction.predictions.detach().cpu().numpy()
            instance_mask = detailed["mask_outputs"].get("instance")

            for index, item in enumerate(chunk):
                graph_id = item.graph_id
                record_truth = truth.get(graph_id)
                arc_truth = (
                    np.asarray(record_truth["edge_truth"], dtype=bool)
                    if record_truth is not None
                    and record_truth.get("edge_truth") is not None
                    else None
                )
                true_label = int(labels[index])
                per_example_weights = (
                    weights_tensor[index].numpy()
                    if weights_tensor.dim() == 3
                    else weights_tensor.numpy()
                )
                examples.append(
                    ExampleRecord(
                        graph_id=graph_id,
                        true_label=true_label,
                        predicted_label=int(predicted[index]),
                        class_scores=scores[index],
                        probabilities=probabilities[index],
                        similarities=similarities[index],
                        attribution=attribution[index],
                        weights=per_example_weights,
                        # k*_i = argmax_k A[i, y_i, k]: the dominant TRUE-class slot.
                        assigned_slot=int(np.argmax(attribution[index, true_label])),
                        instance=_build_role_record(
                            role="instance",
                            role_state=state[0],
                            feature_state=feature_state[0],
                            mask_output=instance_mask,
                            index=index,
                            num_features=num_features,
                            arc_truth=arc_truth,
                            feature_names=feature_names,
                        ),
                        stratum=strata.get(graph_id),
                        metadata=dict(example_metadata.get(graph_id, {})),
                        pair_prototype=None,
                        pair_slot_id=None,
                        pair_parent_graph_id=None,
                    )
                )

            if prototypes is None:
                prototypes = _collect_prototypes(
                    model,
                    detailed,
                    truth,
                    example_metadata,
                    num_features,
                    state[1],
                    feature_state[1],
                    feature_names,
                )
            traversal.update(1)
    finally:
        traversal.close()

    if prototypes is None:
        prototypes = ()

    return RunRecords(
        run_id=run_id,
        split_id=split_id,
        experiment_signature=experiment_signature,
        training_seed=int(training_seed),
        dataset=str(getattr(bundle, "name", "unknown")),
        task=str(getattr(bundle, "task", "unknown")),
        partition=partition,
        state=state,
        feature_state=feature_state,
        num_classes=int(model.num_classes),
        k_per_class=int(model.k_per_class),
        examples=tuple(examples),
        prototypes=prototypes,
        num_forward_batches=batches,
    )


def _collect_prototypes(
    model: Any,
    detailed: dict[str, Any],
    truth: dict[str, Any],
    example_metadata: dict[str, Any],
    num_features: int,
    role_state: str,
    feature_state: str,
    feature_names: tuple[str, ...] | None,
) -> tuple[PrototypeRecord, ...]:
    """Prototype slots, their readouts and their own rationales.

    The prototype arm does not depend on the instance batch, so it is captured
    once from the first batch of the traversal.
    """
    bank = getattr(model, "bank", None)
    if bank is None:
        return ()
    from .model.similarity import task_readout

    readouts = task_readout(detailed["prototype_view"], model.task).detach().cpu().numpy()
    prototype_mask = detailed["mask_outputs"].get("prototype")

    records: list[PrototypeRecord] = []
    for index, slot in enumerate(bank.slots):
        parent_truth = truth.get(slot.parent_id)
        arc_truth = (
            np.asarray(parent_truth["edge_truth"], dtype=bool)
            if parent_truth is not None and parent_truth.get("edge_truth") is not None
            else None
        )
        records.append(
            PrototypeRecord(
                slot_id=slot.slot_id,
                class_index=int(slot.class_index),
                slot_index=int(slot.slot_index),
                parent_graph_id=slot.parent_id,
                source_graph_id=slot.source_graph_id,
                target_node_id=slot.target_node_id,
                readout=readouts[index],
                rationale=_build_role_record(
                    role="prototype",
                    role_state=role_state,
                    feature_state=feature_state,
                    mask_output=prototype_mask,
                    index=index,
                    num_features=num_features,
                    arc_truth=arc_truth,
                    feature_names=feature_names,
                ),
                specialization_label=(
                    str(example_metadata.get(slot.parent_id, {}).get("niche"))
                    if example_metadata.get(slot.parent_id, {}).get("niche") is not None
                    else None
                ),
                specialization_source=(
                    "dataset.example_metadata.niche"
                    if example_metadata.get(slot.parent_id, {}).get("niche") is not None
                    else None
                ),
            )
        )
    return tuple(records)
