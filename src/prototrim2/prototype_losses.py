"""ProtGNN-style prototype losses for ProtoTRIM2.

    L_clst = (1/N) sum_i min_k      d(G_i, P_{y_i, k})
    L_sep  = (1/N) sum_i [ m_sep - min_{c != y_i, k} d(G_i, P_{c, k}) ]_+
    L_div  = sum_c sum_{k<l} max(0, cos(z^P_ck, z^P_cl) - s_max)

Separation is a MARGIN HINGE, not a raw negative distance.  The historical
``-(1/N) sum_i min_{c != y_i, k} d`` form has no "far enough" condition: it
keeps pushing the nearest wrong-class prototype toward maximal separation for
as long as it is optimized.  Under cosine distance ``d = 1 - cos in [0, 2]``
that form is bounded in ``[-2, 0]``, so it does not diverge -- but it still
has no finite semantic target and competes with clustering and CE to dominate
the embedding.  Under squared Euclidean it is genuinely unbounded below.
The hinge gives separation a finite target: once the nearest wrong-class
prototype is at least ``m_sep`` away, the example contributes exactly zero
loss and exactly zero gradient.

Clustering and separation consume the **active** ``SimilarityResult.distance``
-- the same tensor the prediction score was derived from -- so the geometry
optimized by the auxiliary terms can never silently diverge from the geometry
used to predict.  The only way to deviate is the explicit, recorded
``distance_source: pooled_embedding`` escape hatch.

Diversity stays in pooled embedding space even when prediction uses OT or
FGW: it is a prototype-vs-prototype term, and running an all-pairs graph
matching among prototypes every step would be far more expensive than the
regularizer is worth.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def _check_distance(distance: Tensor, labels: Tensor) -> tuple[int, int, int]:
    if distance.ndim != 3:
        raise ValueError(f"distance must be [B, C, K], got {tuple(distance.shape)}")
    batch, num_classes, k_per_class = distance.shape
    if int(labels.numel()) != batch:
        raise ValueError("labels must provide one class per example")
    return batch, num_classes, k_per_class


def clustering_loss(distance: Tensor, labels: Tensor) -> Tensor:
    """``(1/N) sum_i min_k d[i, y_i, k]``: be close to SOME own-class prototype."""
    batch, _, _ = _check_distance(distance, labels)
    rows = torch.arange(batch, device=distance.device)
    own = distance[rows, labels.reshape(-1).long()]        # [B, K]
    return own.min(dim=-1).values.mean()


def nearest_wrong_class_distance(distance: Tensor, labels: Tensor) -> Tensor:
    """``min_{c != y_i, k} d[i, c, k]`` per example, shape ``[B]``."""
    batch, num_classes, _ = _check_distance(distance, labels)
    if num_classes < 2:
        raise ValueError("nearest wrong-class distance needs at least two classes")
    index = labels.reshape(-1).long()
    other = distance.clone()
    rows = torch.arange(batch, device=distance.device)
    other[rows, index] = float("inf")
    return other.flatten(start_dim=1).min(dim=-1).values


def separation_loss(distance: Tensor, labels: Tensor, margin: float) -> Tensor:
    """Bounded margin hinge ``(1/N) sum_i [m_sep - min_{c != y_i,k} d_ick]_+``.

    Per example the loss lies in ``[0, m_sep]``; it is exactly zero, with
    exactly zero gradient, once the nearest wrong-class prototype is at least
    ``margin`` away.  ``margin`` is distance-geometry specific and must be
    supplied explicitly -- there is no default.
    """
    if not float(margin) > 0.0:
        raise ValueError(f"separation margin must be positive, got {margin}")
    _, num_classes, _ = _check_distance(distance, labels)
    if num_classes < 2:
        return distance.new_zeros(())
    nearest = nearest_wrong_class_distance(distance, labels)
    return torch.relu(float(margin) - nearest).mean()


def separation_within_margin_fraction(
    distance: Tensor, labels: Tensor, margin: float
) -> float:
    """Fraction of examples still inside the separation margin (diagnostic).

    Near 0 means the term is inert; near 1 means the margin is unreachable in
    this geometry and should be re-examined rather than up-weighted.
    """
    _, num_classes, _ = _check_distance(distance, labels)
    if num_classes < 2:
        return 0.0
    with torch.no_grad():
        nearest = nearest_wrong_class_distance(distance, labels)
        return float((nearest < float(margin)).to(torch.float32).mean())


def diversity_loss(
    prototype_readout: Tensor,
    slot_classes: Tensor,
    s_max: float,
) -> Tensor:
    """``sum_c sum_{k<l} relu(cos(z_ck, z_cl) - s_max)`` on pooled embeddings.

    ``prototype_readout`` is ``[P, D]`` in canonical class-major slot order;
    ``slot_classes`` is ``[P]``.  Only within-class pairs are penalised.
    """
    if prototype_readout.ndim != 2:
        raise ValueError("prototype_readout must be [P, D]")
    unit = F.normalize(prototype_readout, dim=-1, eps=1e-12)
    gram = unit @ unit.T
    classes = slot_classes.reshape(-1).long()
    same_class = classes[:, None] == classes[None, :]
    upper = torch.triu(torch.ones_like(same_class), diagonal=1).bool()
    pairs = same_class & upper
    if not bool(pairs.any()):
        return prototype_readout.new_zeros(())
    return torch.relu(gram[pairs] - float(s_max)).sum()


def pooled_embedding_distance(
    instance_readout: Tensor,
    prototype_readout: Tensor,
    num_classes: int,
    k_per_class: int,
) -> Tensor:
    """``[B, C, K]`` squared Euclidean distance on pooled readouts.

    Only used by the explicit ``distance_source: pooled_embedding`` escape
    hatch; the default is the active similarity geometry's own distance.
    """
    flat = torch.square(
        instance_readout[:, None, :] - prototype_readout[None, :, :]
    ).sum(dim=-1)
    return flat.view(int(flat.size(0)), int(num_classes), int(k_per_class))
