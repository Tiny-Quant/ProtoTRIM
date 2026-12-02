"""Common similarity interface for ProtoTRIM2.

Every geometry maps an ordered pair ``(instance, prototype)`` to BOTH a
distance and a score:

    d(G, P)      the geometry's own discrepancy
    s(G, P)      the quantity the predictor consumes

There is **no** universal ``offset - distance`` rule.  Each geometry declares
its own ``to_score`` map, which must be

* fixed        chosen once per geometry, never varied at runtime;
* documented   stated in the geometry's docstring;
* nonlearned   no parameter, no temperature, no schedule;
* monotone     decreasing in ``d``;
* reconstructable  recomputable by hand from ``d`` in a named smoke case.

Self-match exclusion is **not** part of this interface: it is a boolean mask
derived from parent identity and owned by the aggregator.  No
sentinel value is ever written into a distance or score tensor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from torch import Tensor


@dataclass(frozen=True)
class ComparisonView:
    """One role's post-mask, post-re-encode data for a comparison geometry.

    Node tensors use dense ``[G, N, ...]`` layouts; the leading axis counts
    examples/graphs. ``root_index`` identifies the target node per example for
    node classification. ``structure`` is the optional ``[G, N, N]``
    normalized rationale structure cost used by structural geometries.
    """

    node_embeddings: Tensor
    node_validity: Tensor
    node_mass: Tensor
    root_index: Tensor | None = None
    structure: Tensor | None = None

    def __post_init__(self) -> None:
        if self.node_embeddings.ndim != 3:
            raise ValueError("node_embeddings must have shape [G,N,D]")
        graphs, nodes = self.node_embeddings.shape[:2]
        if self.node_validity.shape != (graphs, nodes):
            raise ValueError("node_validity must have shape [G,N]")
        if self.node_mass.shape != (graphs, nodes):
            raise ValueError("node_mass must have shape [G,N]")
        if self.root_index is not None:
            if self.root_index.shape != (graphs,):
                raise ValueError("root_index must have shape [G]")
            if bool(((self.root_index < 0) | (self.root_index >= nodes)).any()):
                raise ValueError("root_index entries must refer to a node in the dense view")
        if self.structure is not None and self.structure.shape != (graphs, nodes, nodes):
            raise ValueError("structure must have shape [G,N,N]")


@dataclass(frozen=True)
class SimilarityResult:
    """Output of one similarity geometry over the full instance x slot grid.

    ``distance`` and ``score`` are ``[B, C, K]``; ``score`` is always exactly
    ``geometry.to_score(distance)`` up to the geometry's own documented
    arithmetic (see ``cosine``, where the production score is the primary
    quantity and the distance is derived from it).
    """

    geometry: str
    distance: Tensor
    score: Tensor
    components: dict[str, Tensor] = field(default_factory=dict)
    transport: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.distance.shape != self.score.shape:
            raise ValueError("distance and score must share a shape")
        if self.distance.ndim != 3:
            raise ValueError(f"distance/score must be [B, C, K], got {tuple(self.distance.shape)}")


@runtime_checkable
class Similarity(Protocol):
    """Protocol every Phase-1 geometry implements."""

    geometry: str

    def pair_distance(self, instance: ComparisonView, prototype: ComparisonView) -> Tensor:
        """Return the geometry's scalar distance for one instance/prototype pair."""
        ...

    def to_score(self, distance: Tensor) -> Tensor:
        """The geometry's fixed, documented, nonlearned d -> s map."""
        ...

    def __call__(
        self,
        instance: ComparisonView,
        prototype: ComparisonView,
        *,
        num_classes: int,
        k_per_class: int,
    ) -> SimilarityResult: ...


class PairDistanceMixin:
    """Scalar single-pair entry point backed by the ordinary batched geometry."""

    def pair_distance(self, instance: ComparisonView, prototype: ComparisonView) -> Tensor:
        if instance.node_embeddings.size(0) != 1 or prototype.node_embeddings.size(0) != 1:
            raise ValueError("pair_distance requires exactly one instance and one prototype")
        result = self(
            instance,
            prototype,
            num_classes=1,
            k_per_class=1,
        )
        return result.distance[0, 0, 0]


def reshape_pairs(flat: Tensor, num_classes: int, k_per_class: int) -> Tensor:
    """``[B, P] -> [B, C, K]`` with the canonical class-major slot order (C17)."""
    expected = int(num_classes) * int(k_per_class)
    if int(flat.size(-1)) != expected:
        raise ValueError(
            f"expected {expected} prototype slots on the last axis, got {int(flat.size(-1))}"
        )
    return flat.view(int(flat.size(0)), int(num_classes), int(k_per_class))
