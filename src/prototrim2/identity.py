"""Atomic-run identity for ProtoTRIM2 Phase 2.

Two independent identities, deliberately separated:

``split_id``
    A pure function of *which examples are in which partition*, plus the
    provenance of that assignment.  Two runs over the same membership share a
    ``split_id`` regardless of iteration order.

``experiment_signature``
    A pure function of the *scientific* configuration.  It deliberately
    **excludes** every run-specific field -- training seed, split seed, split
    membership, fold identity, run id, output location -- so that a collection
    of atomic runs that differ only in seed or fold share one signature and
    can be aggregated, while a collection that differs in architecture,
    similarity, masking, aggregation, prototype selection, optimizer, losses
    or dataset generation cannot.

An atomic run is therefore

    AtomicRun = (experiment_signature, split_id, training_seed)

and nothing about one atomic run depends on any other.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

#: Config paths excluded from the experiment signature because they identify a
#: *run*, not the science.  Dotted paths into the resolved config mapping.
RUN_SPECIFIC_CONFIG_PATHS: tuple[tuple[str, ...], ...] = (
    ("training", "seed"),
    ("dataset", "split_seed"),
    ("outputs",),
    ("reporting",),
    ("run", "purpose"),
    ("run", "a0_diagnostics"),
)

SPLIT_PARTITIONS = ("train", "validation", "test")

#: Origin marking the historical two-way split where validation reuses test.
LEGACY_TRAIN_TEST = "legacy_train_test"


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _digest(payload: Any, width: int = 16) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:width]


@dataclass(frozen=True)
class SplitSpec:
    """One train/validation/test assignment plus its provenance.

    ``split_seed`` is the seed that *generated* the split and is distinct from
    the training seed: holding ``split_id`` fixed while varying the training
    seed is exactly what a repeated-seed study requires.
    """

    dataset: str
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    #: ``legacy_train_test`` is the historical two-way split in which the test
    #: partition is reused as validation.  That is a real leak, so it is
    #: permitted only under this explicitly named origin and is never produced
    #: by the stratified generator.
    origin: str = "stratified"
    fold: int | None = None
    fold_family: str | None = None
    split_seed: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "train", tuple(sorted(self.train)))
        object.__setattr__(self, "validation", tuple(sorted(self.validation)))
        object.__setattr__(self, "test", tuple(sorted(self.test)))
        self._validate()

    def _validate(self) -> None:
        for name in SPLIT_PARTITIONS:
            members = getattr(self, name)
            if len(set(members)) != len(members):
                raise ValueError(f"split partition {name!r} contains duplicate ids")
        pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
        if self.origin == LEGACY_TRAIN_TEST:
            # Historical two-way split: validation IS test.  Recorded, not hidden.
            if set(self.validation) != set(self.test):
                raise ValueError(f"origin={LEGACY_TRAIN_TEST!r} requires validation == test")
            pairs = [("train", "validation"), ("train", "test")]
        for left, right in pairs:
            overlap = set(getattr(self, left)) & set(getattr(self, right))
            if overlap:
                raise ValueError(
                    f"split partitions {left!r} and {right!r} overlap on "
                    f"{sorted(overlap)[:5]} ({len(overlap)} ids)"
                )
        if not (self.train or self.validation or self.test):
            raise ValueError("split must contain at least one example")

    @property
    def validation_is_test(self) -> bool:
        """True for the historical leaky two-way split."""
        return self.origin == LEGACY_TRAIN_TEST

    @property
    def counts(self) -> dict[str, int]:
        return {name: len(getattr(self, name)) for name in SPLIT_PARTITIONS}

    @property
    def split_id(self) -> str:
        """Deterministic, permutation-invariant identity of this split."""
        return _digest(
            {
                "dataset": self.dataset,
                "origin": self.origin,
                "fold": self.fold,
                "fold_family": self.fold_family,
                "split_seed": self.split_seed,
                "train": list(self.train),
                "validation": list(self.validation),
                "test": list(self.test),
            }
        )

    def members(self, partition: str) -> tuple[str, ...]:
        if partition not in SPLIT_PARTITIONS:
            raise ValueError(f"unknown partition {partition!r}")
        return getattr(self, partition)

    def validate_against(self, known_ids: set[str]) -> None:
        """Every split member must be a real dataset example."""
        unknown = (set(self.train) | set(self.validation) | set(self.test)) - known_ids
        if unknown:
            raise ValueError(
                f"split contains unknown graph IDs: {sorted(unknown)[:5]} ({len(unknown)} total)"
            )

    def to_payload(self) -> dict[str, Any]:
        return {
            "split_id": self.split_id,
            "dataset": self.dataset,
            "origin": self.origin,
            "fold": self.fold,
            "fold_family": self.fold_family,
            "split_seed": self.split_seed,
            "counts": self.counts,
            "train": list(self.train),
            "validation": list(self.validation),
            "test": list(self.test),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> SplitSpec:
        return cls(
            dataset=str(payload["dataset"]),
            train=tuple(payload["train"]),
            validation=tuple(payload["validation"]),
            test=tuple(payload["test"]),
            origin=str(payload.get("origin", "stratified")),
            fold=payload.get("fold"),
            fold_family=payload.get("fold_family"),
            split_seed=payload.get("split_seed"),
        )

    @classmethod
    def from_mapping(
        cls,
        dataset: str,
        split: dict[str, Sequence[str]],
        *,
        #: ``legacy_train_test`` is the historical two-way split in which the test
        #: partition is reused as validation.  That is a real leak, so it is
        #: permitted only under this explicitly named origin and is never produced
        #: by the stratified generator.
        origin: str = "stratified",
        fold: int | None = None,
        fold_family: str | None = None,
        split_seed: int | None = None,
    ) -> SplitSpec:
        return cls(
            dataset=dataset,
            train=tuple(split["train"]),
            validation=tuple(split["validation"]),
            test=tuple(split["test"]),
            origin=origin,
            fold=fold,
            fold_family=fold_family,
            split_seed=split_seed,
        )


def _prune(payload: Any, path: tuple[str, ...]) -> Any:
    """Return ``payload`` with the dotted ``path`` removed, non-destructively."""
    if not path or not isinstance(payload, dict) or path[0] not in payload:
        return payload
    head, rest = path[0], path[1:]
    pruned = dict(payload)
    if not rest:
        pruned.pop(head, None)
    else:
        pruned[head] = _prune(pruned[head], rest)
    return pruned


def scientific_config(config_payload: dict[str, Any]) -> dict[str, Any]:
    """The resolved config with run-specific fields removed.

    Retains every scientific choice: model architecture, encoder, similarity,
    masking (structural and feature), aggregation, prototype selection
    strategy and its refresh schedule, optimizer, losses, schedules, stage
    structure, and dataset generation parameters.
    """
    payload: Any = config_payload
    for path in RUN_SPECIFIC_CONFIG_PATHS:
        payload = _prune(payload, path)
    return payload


def experiment_signature(config_payload: dict[str, Any]) -> str:
    """Deterministic identity of the *science*, independent of run identity.

    Two atomic runs differing only in training seed, split seed, split
    membership, fold index, run id or output location share this signature.
    Any change to the model family, optimization or dataset generation changes
    it.
    """
    return _digest(scientific_config(config_payload))


def describe_identity(
    config_payload: dict[str, Any],
    split: SplitSpec,
    training_seed: int,
) -> dict[str, Any]:
    """The full atomic-run identity triple, for artifacts."""
    return {
        "experiment_signature": experiment_signature(config_payload),
        "split_id": split.split_id,
        "training_seed": int(training_seed),
    }
