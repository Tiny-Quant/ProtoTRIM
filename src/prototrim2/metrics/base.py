"""Shared metric value type and aggregation helpers (Phase 2).

Every metric returns a :class:`MetricValue` carrying its value **and** the
bookkeeping that makes undefined observations visible.  An undefined
observation is never silently dropped and is never coerced to ``0``: it is
excluded from the mean and counted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

#: Sentinel distinguishing "not applicable to this run" from "value is 0".
NOT_APPLICABLE: None = None


@dataclass(frozen=True)
class MetricValue:
    """A metric value plus its definedness bookkeeping.

    ``value is None`` means the metric is undefined or non-applicable for this
    run; ``n_defined``/``n_undefined`` always account for every observation
    that was considered.
    """

    value: float | None
    n: int = 0
    n_defined: int = 0
    n_undefined: int = 0
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def applicable(self) -> bool:
        return self.value is not None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "value": None if self.value is None else float(self.value),
            "n": int(self.n),
            "n_defined": int(self.n_defined),
            "n_undefined": int(self.n_undefined),
        }
        if self.detail:
            payload["detail"] = self.detail
        return payload


def not_applicable(reason: str, **detail: Any) -> MetricValue:
    """An explicitly non-applicable metric, with the reason recorded."""
    return MetricValue(value=None, detail={"reason": reason, **detail})


def macro_mean(
    values: Sequence[float | None], *, detail: dict[str, Any] | None = None
) -> MetricValue:
    """Unweighted mean over defined entries.

    ``None`` and non-finite entries are undefined: they are excluded from the
    mean and counted, never treated as ``0``.  An all-undefined input yields
    ``value=None``, not ``nan`` and not ``0``.
    """
    defined = [
        float(v) for v in values
        if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v))
    ]
    total = len(values)
    undefined = total - len(defined)
    if not defined:
        return MetricValue(
            value=None, n=total, n_defined=0, n_undefined=undefined,
            detail={"reason": "no defined observations", **(detail or {})},
        )
    return MetricValue(
        value=sum(defined) / len(defined),
        n=total, n_defined=len(defined), n_undefined=undefined,
        detail=dict(detail or {}),
    )


def sample_std(values: Sequence[float]) -> float:
    """Sample standard deviation (ddof=1); exactly ``0.0`` for a single value."""
    numbers = [float(v) for v in values]
    if len(numbers) <= 1:
        return 0.0
    mean = sum(numbers) / len(numbers)
    variance = sum((v - mean) ** 2 for v in numbers) / (len(numbers) - 1)
    return math.sqrt(variance)
