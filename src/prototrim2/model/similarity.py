"""Similarity geometries: the instance-prototype comparison interface.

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
derived from parent identity and owned by the aggregator.  No sentinel value
is ever written into a distance or score tensor.

Two pooled-embedding geometries are implemented, each with its own fixed
distance-to-score map:

    cosine        s = cos(z_G, z_P)                    d = 1 - s
    sqeuclidean   d = ||z_G - z_P||_2^2                s = -d

The cosine **score** is the primary quantity; its distance view is derived
from the score, never the other way round.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch
from torch import Tensor
from torch.nn import functional as F

#: Stabilization epsilon of the validated cosine implementation.  Changing it
#: changes the model.
COSINE_EPS = 1e-8
TASKS = ("graph_classification", "node_classification")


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
    """Protocol every similarity geometry implements."""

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


def task_readout(view: ComparisonView, task: str) -> Tensor:
    """Apply the embedding geometry's explicit graph or target-node readout."""
    if task == "graph_classification":
        return (view.node_embeddings * view.node_mass.unsqueeze(-1)).sum(dim=1)
    if task == "node_classification":
        if view.root_index is None:
            raise ValueError("node_classification similarity requires root_index")
        rows = torch.arange(view.node_embeddings.size(0), device=view.node_embeddings.device)
        return view.node_embeddings[rows, view.root_index]
    raise ValueError(f"task must be one of {TASKS}, got {task!r}")


def cosine_similarity(instance: Tensor, prototypes: Tensor, eps: float = COSINE_EPS) -> Tensor:
    """Return ``[B, P]`` cosine similarities.

    Inputs are ``[B, D]`` instance embeddings and ``[P, D]`` prototype
    embeddings.  This is the exact pre-refactor call and is the production
    cosine score; it must not be routed through any distance view.
    """
    if instance.ndim != 2 or prototypes.ndim != 2 or instance.size(1) != prototypes.size(1):
        raise ValueError("inputs must be [B,D] and [P,D] with equal width")
    return F.cosine_similarity(instance[:, None, :], prototypes[None, :, :], dim=-1, eps=eps)


class CosineSimilarity(PairDistanceMixin):
    """``s = cos(z_G, z_P)``, ``d = 1 - s``.

    ``to_score(d) = 1 - d`` is the declared map.  Production prediction uses
    the directly computed score, so a smoke reconstruction of ``to_score(d)``
    agrees with it to numerical tolerance rather than bitwise (the distance is
    itself derived from the score).
    """

    geometry = "cosine"
    symmetric = True

    def __init__(self, *, task: str = "graph_classification") -> None:
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        self.task = task

    def to_score(self, distance: Tensor) -> Tensor:
        return 1.0 - distance

    def __call__(
        self,
        instance: ComparisonView,
        prototype: ComparisonView,
        *,
        num_classes: int,
        k_per_class: int,
    ) -> SimilarityResult:
        score = reshape_pairs(
            cosine_similarity(
                task_readout(instance, self.task),
                task_readout(prototype, self.task),
            ),
            num_classes,
            k_per_class,
        )
        distance = 1.0 - score
        return SimilarityResult(geometry=self.geometry, distance=distance, score=score)


class SquaredEuclideanSimilarity(PairDistanceMixin):
    """``d = ||z_G - z_P||_2^2``, ``s = -d`` (the ProtGNN embedding distance)."""

    geometry = "sqeuclidean"
    symmetric = True

    def __init__(self, *, task: str = "graph_classification") -> None:
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        self.task = task

    def to_score(self, distance: Tensor) -> Tensor:
        return -distance

    def __call__(
        self,
        instance: ComparisonView,
        prototype: ComparisonView,
        *,
        num_classes: int,
        k_per_class: int,
    ) -> SimilarityResult:
        z_i = task_readout(instance, self.task)
        z_p = task_readout(prototype, self.task)
        if z_i.ndim != 2 or z_p.ndim != 2 or z_i.size(1) != z_p.size(1):
            raise ValueError("readouts must be [B,D] and [P,D] with equal width")
        # Explicit difference rather than the expanded ||a||^2 - 2ab + ||b||^2
        # form: exact for the small widths used here and free of cancellation.
        flat = torch.square(z_i[:, None, :] - z_p[None, :, :]).sum(dim=-1)
        distance = reshape_pairs(flat, num_classes, k_per_class)
        return SimilarityResult(
            geometry=self.geometry, distance=distance, score=self.to_score(distance)
        )


def build_similarity(config, *, task: str = "graph_classification") -> Similarity:
    """Construct the configured embedding similarity geometry."""
    if task not in TASKS:
        raise ValueError(f"Invalid task: {task}")

    if config.type == "cosine":
        return CosineSimilarity(task=task)

    if config.type == "sqeuclidean":
        return SquaredEuclideanSimilarity(task=task)

    raise ValueError(f"Unsupported similarity type: {config.type}")
