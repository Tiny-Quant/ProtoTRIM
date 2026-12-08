"""Atomic training snapshots for ProtoTRIM2 (plan correction 3).

Prototype identity is **model state** for the purposes of epoch/stage
checkpoint selection.  A snapshot therefore captures the pair

    (theta_t, P_t)

where ``theta_t`` is the complete neural ``state_dict`` and ``P_t`` is the
complete prototype-bank state at that epoch: parent identities, slot
assignments, bank revision, selection/refresh history, and which refresh
events have already fired.

Why this must be atomic: if a refresh fires at epoch 20 and the selected best
checkpoint is epoch 15, restoring only ``state_dict()`` would leave the
epoch-20 bank active, so the restored model would NOT reproduce the epoch-15
predictions.  ``TrainingSnapshot`` makes the two inseparable.

Restoring a snapshot:

1. restores neural parameters;
2. restores the prototype bank;
3. rebuilds the prototype batch and edge-topology caches;
4. restores selector event state so already-fired events do not re-fire;
5. reproduces the selected epoch's predictions exactly.

Final artifact serialization may still write ``checkpoint.pt`` and
``prototype_bank.json`` separately; only training-time *selection* has to
treat them as one object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TrainingSnapshot:
    """One atomically restorable training state."""

    state_dict: dict[str, Any]
    bank: dict[str, Any]
    fired_events: list[list[Any]] = field(default_factory=list)
    architecture_events: list[dict[str, Any]] = field(default_factory=list)
    revision: int = 0
    stage_id: str | None = None
    epoch: int | None = None

    def to_payload(self) -> dict[str, Any]:
        """JSON/torch-serializable payload (tensors live in ``state_dict``)."""
        return {
            "state_dict": self.state_dict,
            "bank": self.bank,
            "fired_events": [list(item) for item in self.fired_events],
            "architecture_events": [dict(item) for item in self.architecture_events],
            "revision": int(self.revision),
            "stage_id": self.stage_id,
            "epoch": self.epoch,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> TrainingSnapshot:
        return cls(
            state_dict=payload["state_dict"],
            bank=payload.get("bank", {}),
            fired_events=[list(item) for item in payload.get("fired_events", [])],
            architecture_events=[dict(item) for item in payload.get("architecture_events", [])],
            revision=int(payload.get("revision", 0)),
            stage_id=payload.get("stage_id"),
            epoch=payload.get("epoch"),
        )


def capture_snapshot(
    model: Any,
    *,
    stage_id: str | None = None,
    epoch: int | None = None,
) -> TrainingSnapshot:
    """Capture ``(theta_t, P_t)`` from a live model."""
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bank = model.get_bank_payload() if getattr(model, "bank", None) is not None else {}
    selector = getattr(model, "selector", None)
    fired = selector.fired_events() if selector is not None else []
    revision = len(fired)
    return TrainingSnapshot(
        state_dict=state,
        bank=bank,
        fired_events=fired,
        architecture_events=[dict(item) for item in getattr(model, "architecture_events", [])],
        revision=revision,
        stage_id=stage_id,
        epoch=epoch,
    )


def restore_snapshot(model: Any, snapshot: TrainingSnapshot) -> None:
    """Restore ``(theta_t, P_t)`` atomically onto a live model.

    The bank is restored *after* the parameters, and the model's own
    ``load_bank_payload`` clears the prototype-batch and topology caches, so
    no stale prototype tensor can survive the restore.
    """
    model.load_state_dict(snapshot.state_dict)
    if snapshot.bank:
        model.load_bank_payload(snapshot.bank)
    selector = getattr(model, "selector", None)
    if selector is not None:
        selector.restore_fired_events(snapshot.fired_events)
    if hasattr(model, "architecture_events"):
        model.architecture_events = [dict(item) for item in snapshot.architecture_events]
    if hasattr(model, "_frozen_context_cache"):
        model._frozen_context_cache.clear()
