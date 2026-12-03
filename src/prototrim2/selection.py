"""Prototype parent selection for ProtoTRIM2.

Prototype parents are always **real class-matched training examples**.

    initialization   seeded random, for EVERY strategy; no geometry is
                     consulted, so no selection can read an untrained encoder
    refresh          explicit discrete events keyed on (stage_id, epoch);
                     deterministic classwise full-matrix K-medoids over
                     caller-supplied distances, outside backpropagation

    random    no refresh events
    encoded   exactly one refresh event, bank frozen afterwards
    updated   one or more refresh events

There is no periodic (``every_n_epochs``) refresh, and no distributional or
trainable parent sampler: parent identity is never a learned random variable.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from torch_geometric.data import Data

SelectionHistoryEvent = dict[str, Any]


def stable_seed(seed: int, *parts: object) -> int:
    """Process-independent derived seed: ``sha256(seed|parts)[:8]``."""
    material = "|".join([str(int(seed))] + [str(part) for part in parts])
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


@dataclass(frozen=True)
class GraphCandidate:
    """One prototype-eligible training example.

    ``graph_id`` is the example identity used for self-match exclusion, the
    topology cache, and split membership.  For node tasks the example is a
    target-centred ego graph, and ``source_graph_id``/``target_node_id`` record
    which node of which source graph it is centred on.  Prototype parent
    identity for a node task is the pair (source graph, target node), not the
    source graph alone.
    """

    graph_id: str
    label: int
    data: Data
    source_graph_id: str | None = None
    target_node_id: int | None = None


@dataclass(frozen=True)
class PrototypeSlot:
    class_index: int
    slot_index: int
    parent_id: str
    parent: Data
    source_graph_id: str | None = None
    target_node_id: int | None = None

    @property
    def slot_id(self) -> str:
        return f"class_{self.class_index}_prototype_{self.slot_index + 1}"

    @classmethod
    def from_candidate(
        cls, class_index: int, slot_index: int, candidate: GraphCandidate
    ) -> PrototypeSlot:
        return cls(
            class_index=int(class_index),
            slot_index=int(slot_index),
            parent_id=candidate.graph_id,
            parent=candidate.data,
            source_graph_id=candidate.source_graph_id,
            target_node_id=candidate.target_node_id,
        )


@dataclass(frozen=True)
class PrototypeBank:
    slots: tuple[PrototypeSlot, ...]
    num_classes: int
    k_per_class: int
    algorithm: str = "random"
    history: tuple[SelectionHistoryEvent, ...] = ()

    def __post_init__(self) -> None:
        expected_slots = int(self.num_classes) * int(self.k_per_class)
        if len(self.slots) != expected_slots:
            raise ValueError(f"expected {expected_slots} prototype slots, got {len(self.slots)}")
        seen_ids: set[str] = set()
        seen_parents_per_class: dict[int, set[str]] = {}
        for slot in self.slots:
            if slot.slot_id in seen_ids:
                raise ValueError(f"duplicate prototype slot id: {slot.slot_id}")
            seen_ids.add(slot.slot_id)
            expected_id = f"class_{slot.class_index}_prototype_{slot.slot_index + 1}"
            if slot.slot_id != expected_id:
                raise ValueError(
                    f"slot id {slot.slot_id!r} does not match canonical form {expected_id!r}"
                )
            if not (0 <= slot.class_index < self.num_classes):
                raise ValueError(f"slot class_index {slot.class_index} out of range")
            if not (0 <= slot.slot_index < self.k_per_class):
                raise ValueError(f"slot slot_index {slot.slot_index} out of range")
            class_parents = seen_parents_per_class.setdefault(slot.class_index, set())
            if slot.parent_id in class_parents:
                raise ValueError(
                    f"duplicate parent {slot.parent_id!r} within class {slot.class_index}"
                )
            class_parents.add(slot.parent_id)

    @property
    def parents(self) -> tuple[Data, ...]:
        return tuple(slot.parent for slot in self.slots)

    @property
    def parent_ids(self) -> tuple[str, ...]:
        return tuple(slot.parent_id for slot in self.slots)

    @property
    def slot_classes(self) -> tuple[int, ...]:
        return tuple(slot.class_index for slot in self.slots)


def _validate_candidates(
    candidates: Sequence[GraphCandidate], training_ids: set[str] | None
) -> list[GraphCandidate]:
    ordered = sorted(candidates, key=lambda item: item.graph_id)
    if len({item.graph_id for item in ordered}) != len(ordered):
        raise ValueError("candidate graph IDs must be unique")
    eligible = {item.graph_id for item in ordered} if training_ids is None else training_ids
    if not {item.graph_id for item in ordered}.issubset(eligible):
        raise ValueError("prototype candidates must be training examples")
    return ordered


def _make_history_event(
    *,
    epoch: int | None,
    class_index: int,
    slot_index: int,
    previous_parent_id: str | None,
    new_parent_id: str,
    event_type: str,
    event_index: int,
    extra: dict[str, Any] | None = None,
) -> SelectionHistoryEvent:
    event: SelectionHistoryEvent = {
        "epoch": epoch,
        "class": class_index,
        "slot": slot_index,
        "slot_id": f"class_{class_index}_prototype_{slot_index + 1}",
        "previous_parent_id": previous_parent_id,
        "new_parent_id": new_parent_id,
        "event_type": event_type,
        "event_index": event_index,
    }
    if extra:
        event.update(extra)
    return event


def select_fixed_random(
    candidates: Sequence[GraphCandidate],
    *,
    num_classes: int,
    k_per_class: int,
    seed: int,
    training_ids: set[str] | None = None,
    event_index: int = 0,
) -> PrototypeBank:
    """Select K distinct real training graphs per class using a fixed seed."""
    if k_per_class < 1:
        raise ValueError("k_per_class must be >= 1")
    ordered = _validate_candidates(candidates, training_ids)
    rng = np.random.default_rng(int(seed))
    slots: list[PrototypeSlot] = []
    events: list[SelectionHistoryEvent] = []
    for class_index in range(num_classes):
        members = [item for item in ordered if int(item.label) == class_index]
        if len(members) < k_per_class:
            raise ValueError(f"class {class_index} has fewer than {k_per_class} candidates")
        picked = rng.choice(len(members), size=k_per_class, replace=False)
        for slot_index, position in enumerate(sorted(int(value) for value in picked)):
            item = members[position]
            slots.append(PrototypeSlot.from_candidate(class_index, slot_index, item))
            events.append(
                _make_history_event(
                    epoch=0,
                    class_index=class_index,
                    slot_index=slot_index,
                    previous_parent_id=None,
                    new_parent_id=item.graph_id,
                    event_type="initial_random",
                    event_index=event_index,
                )
            )
    return PrototypeBank(tuple(slots), int(num_classes), int(k_per_class), "random", tuple(events))


@dataclass(frozen=True)
class KMedoidsResult:
    """Classwise medoids and auditable PAM diagnostics."""

    medoid_ids: dict[int, tuple[str, ...]]
    class_metadata: dict[int, dict[str, Any]]


def select_kmedoids(
    candidate_ids: Sequence[str],
    labels: Sequence[int],
    distances: np.ndarray,
    k: int,
    *,
    symmetry: str = "symmetric",
    symmetry_atol: float = 1e-10,
) -> KMedoidsResult:
    """Select real class-matched medoids using deterministic PAM BUILD/SWAP.

    ``distances[i, j]`` is a caller-supplied dissimilarity between candidate
    IDs ``i`` and ``j``. The matrix must be finite and symmetric;
    asymmetric inputs are rejected, never silently symmetrized. Its diagonal
    is preserved as ``raw_diagonal`` metadata but explicitly set to zero in the
    selection copy. BUILD and best-improving SWAP use the exact supplied
    full-pool distances. The result is a deterministic one-swap local optimum,
    not a global combinatorial optimum guarantee.
    """
    ids = [str(graph_id) for graph_id in candidate_ids]
    label_values = np.asarray(labels)
    matrix = np.asarray(distances, dtype=np.float64)
    if len(ids) == 0:
        raise ValueError("candidate_ids must not be empty")
    if len(set(ids)) != len(ids):
        raise ValueError("candidate IDs must be unique")
    if label_values.ndim != 1 or label_values.shape[0] != len(ids):
        raise ValueError("labels must be one-dimensional and aligned with candidate_ids")
    if not np.issubdtype(label_values.dtype, np.integer):
        raise ValueError("labels must contain integers")
    if k < 1:
        raise ValueError("k must be >= 1")
    if symmetry != "symmetric":
        raise ValueError("only symmetric distance matrices are supported")
    if symmetry_atol < 0 or not np.isfinite(symmetry_atol):
        raise ValueError("symmetry_atol must be finite and non-negative")
    if matrix.shape != (len(ids), len(ids)):
        raise ValueError(f"distances must have shape ({len(ids)}, {len(ids)}), got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("distances must contain only finite values")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=symmetry_atol):
        raise ValueError("distances must be symmetric; matrix is not modified")

    order = sorted(range(len(ids)), key=lambda i: ids[i])
    ids = [ids[i] for i in order]
    label_values = label_values[order].astype(np.int64, copy=False)
    matrix = matrix[np.ix_(order, order)].copy()
    raw_diagonal = np.diag(matrix).copy()
    # Candidate self-distance must not affect medoid objective, regardless of
    # provider-specific diagonal metadata.
    np.fill_diagonal(matrix, 0.0)

    medoids_by_class: dict[int, tuple[str, ...]] = {}
    metadata_by_class: dict[int, dict[str, Any]] = {}
    for class_label in sorted(int(value) for value in np.unique(label_values)):
        positions = [i for i, value in enumerate(label_values) if int(value) == class_label]
        class_ids = [ids[i] for i in positions]
        if len(class_ids) < k:
            raise ValueError(f"class {class_label} has fewer than k={k} candidates")
        class_distances = matrix[np.ix_(positions, positions)]
        class_raw_diagonal = raw_diagonal[positions]

        def objective(
            medoid_positions: Sequence[int], distances: np.ndarray = class_distances
        ) -> float:
            return float(distances[:, medoid_positions].min(axis=1).sum())

        build_tie_count = 0
        medoids: list[int] = []
        build_started = time.perf_counter()
        for _ in range(k):
            options: list[tuple[float, str, int]] = []
            for candidate_position in range(len(class_ids)):
                if candidate_position in medoids:
                    continue
                proposed = [*medoids, candidate_position]
                options.append(
                    (objective(proposed), class_ids[candidate_position], candidate_position)
                )
            best_objective = min(value for value, _, _ in options)
            tied = [option for option in options if option[0] == best_objective]
            build_tie_count += len(tied) - 1
            medoids.append(min(tied, key=lambda option: option[1])[2])
        build_seconds = time.perf_counter() - build_started
        initial_medoids = [class_ids[position] for position in medoids]

        swap_tie_count = 0
        swap_evaluations = 0
        swap_count = 0
        swap_started = time.perf_counter()
        while True:
            current_objective = objective(medoids)
            non_medoids = [i for i in range(len(class_ids)) if i not in medoids]
            swaps: list[tuple[float, str, str, int, int]] = []
            for removed in medoids:
                for added in non_medoids:
                    proposed = [added if position == removed else position for position in medoids]
                    proposed_objective = objective(proposed)
                    swap_evaluations += 1
                    if proposed_objective < current_objective:
                        swaps.append(
                            (
                                proposed_objective,
                                class_ids[removed],
                                class_ids[added],
                                removed,
                                added,
                            )
                        )
            if not swaps:
                termination_reason = "one_swap_local_optimum"
                break
            best_objective = min(option[0] for option in swaps)
            tied = [option for option in swaps if option[0] == best_objective]
            swap_tie_count += len(tied) - 1
            chosen_swap = min(tied, key=lambda option: (option[1], option[2]))
            medoids = [
                chosen_swap[4] if position == chosen_swap[3] else position for position in medoids
            ]
            swap_count += 1

        final_medoids = tuple(sorted(class_ids[position] for position in medoids))
        medoids_by_class[class_label] = final_medoids
        assignment = {
            graph_id: class_ids[
                min(
                    medoids,
                    key=lambda medoid_position: (
                        float(class_distances[candidate_position, medoid_position]),
                        class_ids[medoid_position],
                    ),
                )
            ]
            for candidate_position, graph_id in enumerate(class_ids)
        }
        class_matrix_hash = hashlib.sha256(
            np.ascontiguousarray(class_distances, dtype=np.float64).tobytes()
        ).hexdigest()
        metadata_by_class[class_label] = {
            "algorithm": "pam_build_swap_full_matrix",
            "distance_semantics": "symmetric",
            "selection_diagonal_policy": "explicit_zero",
            "candidate_ids": class_ids,
            "candidate_set_sha256": hashlib.sha256(
                "\n".join(class_ids).encode("utf-8")
            ).hexdigest(),
            "matrix_sha256": class_matrix_hash,
            "matrix_dtype": "float64",
            "raw_diagonal": {
                graph_id: float(value)
                for graph_id, value in zip(class_ids, class_raw_diagonal, strict=True)
            },
            "initial_medoids": initial_medoids,
            "final_medoids": list(final_medoids),
            "assignments": assignment,
            "objective": objective(medoids),
            "build_seconds": build_seconds,
            "swap_seconds": time.perf_counter() - swap_started,
            "iteration_count": swap_count,
            "swap_count": swap_count,
            "swap_evaluations": swap_evaluations,
            "tie_break_rule": "ascending_graph_id; swaps ordered by removed_then_added_id",
            "build_tie_count": build_tie_count,
            "swap_tie_count": swap_tie_count,
            "termination_reason": termination_reason,
            "optimality": "one_swap_local_optimum; no global combinatorial guarantee",
        }

    return KMedoidsResult(medoids_by_class, metadata_by_class)


def select_kmedoids_bank(
    candidates: Sequence[GraphCandidate],
    *,
    num_classes: int,
    k_per_class: int,
    distances: np.ndarray,
    training_ids: set[str] | None = None,
    event_index: int = 0,
    epoch: int | None = None,
    stage_id: str | None = None,
    previous_bank: PrototypeBank | None = None,
) -> PrototypeBank:
    """Build real prototype slots from a caller-supplied full-pool matrix."""
    ordered = _validate_candidates(candidates, training_ids)
    if len(ordered) == 0:
        raise ValueError("candidates must not be empty")
    labels = [int(candidate.label) for candidate in ordered]
    if set(labels) != set(range(int(num_classes))):
        raise ValueError("candidates must include exactly the configured classes")
    result = select_kmedoids(
        [candidate.graph_id for candidate in ordered],
        labels,
        distances,
        int(k_per_class),
    )
    candidate_by_id = {candidate.graph_id: candidate for candidate in ordered}
    previous_parents: dict[tuple[int, int], str] = {}
    if previous_bank is not None:
        previous_parents = {
            (slot.class_index, slot.slot_index): slot.parent_id for slot in previous_bank.slots
        }

    slots: list[PrototypeSlot] = []
    events: list[SelectionHistoryEvent] = []
    for class_index in range(int(num_classes)):
        medoid_ids = result.medoid_ids[class_index]
        class_metadata = result.class_metadata[class_index]
        for slot_index, parent_id in enumerate(medoid_ids):
            parent = candidate_by_id[parent_id]
            slots.append(PrototypeSlot.from_candidate(class_index, slot_index, parent))
            events.append(
                _make_history_event(
                    epoch=epoch,
                    class_index=class_index,
                    slot_index=slot_index,
                    previous_parent_id=previous_parents.get((class_index, slot_index)),
                    new_parent_id=parent_id,
                    event_type="refresh_kmedoids",
                    event_index=event_index,
                    extra={"stage": stage_id, **class_metadata},
                )
            )
    return PrototypeBank(
        tuple(slots), int(num_classes), int(k_per_class), "kmedoids", tuple(events)
    )


class PrototypeSelector:
    """Phase 1 selector: random initial bank + explicit discrete refresh events.

    Initialization is ALWAYS seeded-random over real
    class-matched training examples for every strategy; no geometry is
    consulted at initialization, so no selection can read an untrained
    encoder. Caller-supplied distances are consumed only at the explicit
    ``refresh_at`` events:

        random   no events
        encoded  exactly one event, bank frozen afterwards
        updated  one or more events

    There is no periodic refresh and no distributional/trainable parent
    sampler.  A refresh is a deterministic discrete reassignment of real
    training examples, performed outside backpropagation.
    """

    def __init__(
        self,
        *,
        num_classes: int,
        k_per_class: int,
        strategy: str,
        seed: int,
        refresh_at: Sequence[Any] = (),
        refresh_after_best: Sequence[str] = (),
    ) -> None:
        self.num_classes = int(num_classes)
        self.k_per_class = int(k_per_class)
        self.strategy = str(strategy)
        self.seed = int(seed)
        if self.strategy == "barycenter_diverse":
            raise ValueError(
                "barycenter_diverse is implemented only by the experimental "
                "prototrim2.search diagnostic runner"
            )
        if self.strategy not in ("random", "encoded", "updated"):
            raise ValueError(
                f"unsupported canonical prototype-selection strategy {self.strategy!r}"
            )
        # Normalize to an ordered tuple of (stage_id, epoch) keys.  Accepts
        # RefreshEventConfig objects or plain (stage, epoch) pairs.
        self.refresh_at: tuple[tuple[str, int], ...] = tuple(
            (str(e.stage), int(e.epoch)) if hasattr(e, "stage") else (str(e[0]), int(e[1]))
            for e in refresh_at
        )
        self.refresh_after_best_stages = tuple(str(stage) for stage in refresh_after_best)
        refresh_count = len(self.refresh_at) + len(self.refresh_after_best_stages)
        if self.strategy == "random" and refresh_count:
            raise ValueError("random strategy must not declare refresh events")
        if self.strategy == "encoded" and refresh_count != 1:
            raise ValueError("encoded strategy requires exactly one refresh event")
        if self.strategy == "updated" and not refresh_count:
            raise ValueError("updated strategy requires at least one refresh event")
        if len(set(self.refresh_after_best_stages)) != len(self.refresh_after_best_stages):
            raise ValueError("refresh_after_best stage IDs must be unique")
        self._fired: set[tuple[str, int]] = set()

    # -- event state (part of the atomic training snapshot) -----------------

    def fired_events(self) -> list[list[Any]]:
        """Serializable record of already-fired events."""
        return [[stage, epoch] for stage, epoch in sorted(self._fired)]

    def restore_fired_events(self, fired: Sequence[Any]) -> None:
        """Restore which events have already fired (snapshot restore, C13)."""
        self._fired = {(str(item[0]), int(item[1])) for item in fired}

    def event_index(self, stage_id: str, epoch: int) -> int | None:
        """One-based index of this event in the declared list, else None."""
        key = (str(stage_id), int(epoch))
        for position, declared in enumerate(self.refresh_at):
            if declared == key:
                return position + 1
        return None

    def should_refresh(self, stage_id: str, epoch: int) -> bool:
        """True when ``(stage_id, epoch)`` is a declared, not-yet-fired event."""
        key = (str(stage_id), int(epoch))
        return key in self.refresh_at and key not in self._fired

    def should_refresh_after_best(self, stage_id: str) -> bool:
        """True when a selected stage checkpoint has a declared parent refresh."""
        key = (f"after_best:{stage_id}", 0)
        return str(stage_id) in self.refresh_after_best_stages and key not in self._fired

    # -- selection ----------------------------------------------------------

    def initialize(
        self,
        candidates: Sequence[GraphCandidate],
        training_ids: set[str] | None = None,
    ) -> PrototypeBank:
        """Seeded-random real class-matched parents, for every strategy (C12)."""
        return select_fixed_random(
            candidates,
            num_classes=self.num_classes,
            k_per_class=self.k_per_class,
            seed=self.seed,
            training_ids=training_ids,
            event_index=0,
        )

    def refresh(
        self,
        *,
        stage_id: str,
        epoch: int,
        bank: PrototypeBank,
        candidates: Sequence[GraphCandidate],
        distances: np.ndarray,
        training_ids: set[str] | None = None,
    ) -> PrototypeBank:
        """Execute one declared refresh event and mark it fired."""
        index = self.event_index(stage_id, epoch)
        if index is None:
            raise ValueError(f"({stage_id!r}, {epoch}) is not a declared refresh event")
        new_bank = select_kmedoids_bank(
            candidates,
            num_classes=self.num_classes,
            k_per_class=self.k_per_class,
            distances=distances,
            training_ids=training_ids,
            event_index=index,
            epoch=epoch,
            stage_id=stage_id,
            previous_bank=bank,
        )
        self._fired.add((str(stage_id), int(epoch)))
        return PrototypeBank(
            new_bank.slots,
            bank.num_classes,
            bank.k_per_class,
            "kmedoids",
            tuple(list(bank.history) + list(new_bank.history)),
        )

    def refresh_after_best(
        self,
        *,
        stage_id: str,
        epoch: int,
        bank: PrototypeBank,
        candidates: Sequence[GraphCandidate],
        distances: np.ndarray,
        training_ids: set[str] | None = None,
    ) -> PrototypeBank:
        """Refresh immediately after restoring a declared stage's best snapshot."""
        stage_id = str(stage_id)
        if not self.should_refresh_after_best(stage_id):
            raise ValueError(f"no unfired refresh_after_best event for stage {stage_id!r}")
        event_index = len(self.refresh_at) + self.refresh_after_best_stages.index(stage_id) + 1
        new_bank = select_kmedoids_bank(
            candidates,
            num_classes=self.num_classes,
            k_per_class=self.k_per_class,
            distances=distances,
            training_ids=training_ids,
            event_index=event_index,
            epoch=int(epoch),
            stage_id=stage_id,
            previous_bank=bank,
        )
        history = []
        for item in new_bank.history:
            event = dict(item)
            event["refresh_trigger"] = "after_best_checkpoint"
            history.append(event)
        self._fired.add((f"after_best:{stage_id}", 0))
        return PrototypeBank(
            new_bank.slots,
            bank.num_classes,
            bank.k_per_class,
            "kmedoids",
            tuple(list(bank.history) + history),
        )


def bank_to_json(bank: PrototypeBank) -> dict[str, Any]:
    """Serialize bank provenance (no tensors)."""
    return {
        "algorithm": bank.algorithm,
        "num_classes": bank.num_classes,
        "k_per_class": bank.k_per_class,
        "slots": [
            {
                "slot_id": slot.slot_id,
                "class_index": slot.class_index,
                "slot_index": slot.slot_index,
                "parent_graph_id": slot.parent_id,
                "source_graph_id": slot.source_graph_id,
                "target_node_id": slot.target_node_id,
            }
            for slot in bank.slots
        ],
        "history": list(bank.history),
    }


def restore_bank(candidates: Sequence[GraphCandidate], payload: dict[str, Any]) -> PrototypeBank:
    """Rebuild a bank from persisted parent IDs and history."""
    lookup = {item.graph_id: item for item in candidates}
    slots: list[PrototypeSlot] = []
    for slot in payload.get("slots", []):
        parent_id = str(slot["parent_graph_id"])
        if parent_id not in lookup:
            raise ValueError(f"persisted prototype parent {parent_id!r} is not a candidate")
        parent = lookup[parent_id]
        restored_slot = PrototypeSlot.from_candidate(
            int(slot["class_index"]), int(slot["slot_index"]), parent
        )
        for key, restored in (
            ("source_graph_id", restored_slot.source_graph_id),
            ("target_node_id", restored_slot.target_node_id),
        ):
            if key in slot and slot[key] is not None and restored is not None:
                expected = type(restored)(slot[key])
                if expected != restored:
                    raise ValueError(
                        f"persisted {key} {slot[key]!r} for parent {parent_id!r} "
                        f"does not match the candidate value {restored!r}"
                    )
        if restored_slot.slot_id != str(slot.get("slot_id", restored_slot.slot_id)):
            raise ValueError(
                f"persisted slot id {slot.get('slot_id')!r} inconsistent with "
                f"class_index={restored_slot.class_index} slot_index={restored_slot.slot_index}"
            )
        if restored_slot.class_index != int(parent.label):
            raise ValueError(
                f"slot {restored_slot.slot_id} class {restored_slot.class_index} "
                f"does not match parent label {int(parent.label)}"
            )
        slots.append(restored_slot)
    return PrototypeBank(
        tuple(slots),
        int(payload["num_classes"]),
        int(payload["k_per_class"]),
        str(payload.get("algorithm", "unknown")),
        tuple(payload.get("history", [])),
    )
