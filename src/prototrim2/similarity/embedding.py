"""Pooled-embedding similarity geometries.

Two geometries, each with its own fixed distance-to-score map:

    cosine        s = cos(z_G, z_P)                    d = 1 - s
    sqeuclidean   d = ||z_G - z_P||_2^2                s = -d

The cosine **score** is the primary quantity; its distance view is derived from the score,
never the other way round.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .base import ComparisonView, PairDistanceMixin, SimilarityResult, reshape_pairs

#: Stabilization epsilon of the validated cosine implementation.  Changing it
#: changes the model.
COSINE_EPS = 1e-8
TASKS = ("graph_classification", "node_classification")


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
