import pytest
import torch

from prototrim2.similarity.base import ComparisonView
from prototrim2.similarity.embedding import (
    COSINE_EPS,
    CosineSimilarity,
    SquaredEuclideanSimilarity,
    cosine_similarity,
    task_readout,
)


def make_view(nodes, masses=None, roots=None):
    """Small deterministic ComparisonView for testing."""
    h = torch.as_tensor(nodes, dtype=torch.float64)
    if masses is None:
        masses = torch.ones(h.shape[:2], dtype=h.dtype)

    return ComparisonView(
        node_embeddings=h,
        node_validity=torch.ones(h.shape[:2], dtype=torch.bool),
        node_mass=torch.as_tensor(masses, dtype=h.dtype),
        root_index=None if roots is None else torch.tensor(roots),
    )


# 1. Graph readout is a weighted sum.
def test_graph_readout():
    view = make_view(
        [[[1, 0], [0, 2]]],
        masses=[[2, 3]],
    )
    actual = task_readout(view, "graph_classification")
    torch.testing.assert_close(
        actual, torch.tensor([[2., 6.]], dtype=torch.float64)
    )


# 2. Zero-mass padded nodes do not affect the readout.
def test_graph_readout_ignores_zero_mass():
    view = make_view(
        [[[1, 2], [100, 200]]],
        masses=[[1, 0]],
    )
    actual = task_readout(view, "graph_classification")
    torch.testing.assert_close(
        actual, torch.tensor([[1., 2.]], dtype=torch.float64)
    )


# 3. Node classification extracts the target node.
def test_node_readout():
    view = make_view(
        [
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
        ],
        roots=[1, 0],
    )
    actual = task_readout(view, "node_classification")
    expected = torch.tensor([[3., 4.], [5., 6.]], dtype=torch.float64)
    torch.testing.assert_close(actual, expected)


# 4. Invalid tasks or missing root indices raise errors.
def test_invalid_task_readout():
    view = make_view([[[1, 2]]])

    with pytest.raises(ValueError):
        task_readout(view, "invalid_task")

    with pytest.raises(ValueError):
        task_readout(view, "node_classification")


# 5. Cosine scores match hand calculations.
def test_cosine_similarity():
    instance = torch.tensor([[1., 0.], [1., 1.]])
    prototypes = torch.tensor([[1., 0.], [0., 1.]])

    actual = cosine_similarity(instance, prototypes)
    expected = torch.tensor([
        [1., 0.],
        [2**-0.5, 2**-0.5],
    ])
    torch.testing.assert_close(actual, expected)


# 6. Zero vectors give finite cosine scores.
def test_cosine_zero_vector():
    instance = torch.zeros(1, 2)
    prototypes = torch.tensor([[1., 0.]])

    actual = cosine_similarity(
        instance, prototypes, eps=COSINE_EPS
    )
    assert torch.isfinite(actual).all()
    assert actual.item() == 0.0


# 7. Invalid cosine dimensions are rejected.
def test_cosine_invalid_shapes():
    with pytest.raises(ValueError):
        cosine_similarity(torch.ones(2), torch.ones(1, 2))

    with pytest.raises(ValueError):
        cosine_similarity(torch.ones(1, 2), torch.ones(1, 3))


# 8. Cosine geometry preserves class-major prototype order.
def test_cosine_geometry():
    instance = make_view([
        [[1, 0]],
        [[0, 1]],
    ])
    prototypes = make_view([
        [[1, 0]],   # Class 0, slot 0
        [[0, 1]],   # Class 0, slot 1
        [[-1, 0]],  # Class 1, slot 0
        [[0, -1]],  # Class 1, slot 1
    ])

    result = CosineSimilarity()(
        instance, prototypes, num_classes=2, k_per_class=2
    )

    expected = torch.tensor([
        [[1., 0.], [-1., 0.]],
        [[0., 1.], [0., -1.]],
    ], dtype=torch.float64)

    assert result.score.shape == (2, 2, 2)
    torch.testing.assert_close(result.score, expected)
    torch.testing.assert_close(result.distance, 1 - expected)


# 9. Squared Euclidean distances match hand calculations.
def test_squared_euclidean_geometry():
    instance = make_view([
        [[1, 0]],
        [[0, 1]],
    ])
    prototypes = make_view([
        [[1, 0]],
        [[0, 1]],
        [[-1, 0]],
        [[0, -1]],
    ])

    result = SquaredEuclideanSimilarity()(
        instance, prototypes, num_classes=2, k_per_class=2
    )

    expected = torch.tensor([
        [[0., 2.], [4., 2.]],
        [[2., 0.], [2., 4.]],
    ], dtype=torch.float64)

    torch.testing.assert_close(result.distance, expected)
    torch.testing.assert_close(result.score, -expected)


# 10. Distance-to-score maps are fixed and correct.
def test_score_maps():
    d = torch.tensor([0., 0.5, 2.])

    torch.testing.assert_close(
        CosineSimilarity().to_score(d), 1 - d
    )
    torch.testing.assert_close(
        SquaredEuclideanSimilarity().to_score(d), -d
    )


# 11. Pair distance agrees with the batched calculation.
@pytest.mark.parametrize(
    "geometry", [CosineSimilarity, SquaredEuclideanSimilarity]
)
def test_pair_distance(geometry):
    a = make_view([[[1, 2]]])
    b = make_view([[[2, 1]]])
    method = geometry()

    direct = method.pair_distance(a, b)
    batched = method(
        a, b, num_classes=1, k_per_class=1
    ).distance[0, 0, 0]

    assert direct.ndim == 0
    torch.testing.assert_close(direct, batched)


# 12. Both geometries are symmetric.
@pytest.mark.parametrize(
    "geometry", [CosineSimilarity, SquaredEuclideanSimilarity]
)
def test_similarity_symmetry(geometry):
    a = make_view([[[1, 2]]])
    b = make_view([[[3, 4]]])
    method = geometry()

    torch.testing.assert_close(
        method.pair_distance(a, b),
        method.pair_distance(b, a),
    )


# 13. Incompatible prototype counts are rejected.
@pytest.mark.parametrize(
    "geometry", [CosineSimilarity, SquaredEuclideanSimilarity]
)
def test_incorrect_prototype_count(geometry):
    a = make_view([[[1, 0]]])
    p = make_view([[[1, 0]], [[0, 1]]])

    with pytest.raises(ValueError):
        geometry()(a, p, num_classes=2, k_per_class=2)


# 14. Similarity operations propagate gradients.
@pytest.mark.parametrize(
    "geometry", [CosineSimilarity, SquaredEuclideanSimilarity]
)
def test_similarity_gradients(geometry):
    h_i = torch.tensor(
        [[[1., 2.]]], dtype=torch.float64, requires_grad=True
    )
    h_p = torch.tensor(
        [[[2., -1.]]], dtype=torch.float64, requires_grad=True
    )

    instance = make_view(h_i)
    prototype = make_view(h_p)

    result = geometry()(
        instance, prototype, num_classes=1, k_per_class=1
    )
    result.score.sum().backward()

    for h in (h_i, h_p):
        assert h.grad is not None
        assert torch.isfinite(h.grad).all()
        assert h.grad.abs().sum() > 0

