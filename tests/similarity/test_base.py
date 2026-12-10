
from dataclasses import FrozenInstanceError

import pytest
import torch

from prototrim2.model.similarity import (
    ComparisonView,
    PairDistanceMixin,
    Similarity,
    SimilarityResult,
    reshape_pairs,
)


def make_view(
    n_graphs=2,
    n_nodes=3,
    dim=4,
    root_index=None,
    structure=None,
):
    return ComparisonView(
        node_embeddings=torch.ones(
            n_graphs, n_nodes, dim, dtype=torch.float64
        ),
        node_validity=torch.ones(
            n_graphs, n_nodes, dtype=torch.bool
        ),
        node_mass=torch.full(
            (n_graphs, n_nodes),
            1.0 / n_nodes,
            dtype=torch.float64,
        ),
        root_index=root_index,
        structure=structure,
    )


# --------------------------------------------------
# 1. ComparisonView
# --------------------------------------------------

def test_comparison_view_valid():
    view = make_view()

    assert view.node_embeddings.shape == (2, 3, 4)
    assert view.node_validity.shape == (2, 3)
    assert view.node_mass.shape == (2, 3)
    assert view.root_index is None
    assert view.structure is None


def test_comparison_view_optional_fields():
    roots = torch.tensor([0, 2])
    structure = torch.zeros(2, 3, 3)

    view = make_view(
        root_index=roots,
        structure=structure,
    )

    torch.testing.assert_close(view.root_index, roots)
    torch.testing.assert_close(view.structure, structure)


def test_invalid_embedding_shape():
    with pytest.raises(ValueError, match="node_embeddings"):
        ComparisonView(
            node_embeddings=torch.ones(2, 4),
            node_validity=torch.ones(2, 4),
            node_mass=torch.ones(2, 4),
        )


@pytest.mark.parametrize("field", [
    "node_validity",
    "node_mass",
])
def test_invalid_node_tensor_shape(field):
    kwargs = dict(
        node_embeddings=torch.ones(2, 3, 4),
        node_validity=torch.ones(2, 3),
        node_mass=torch.ones(2, 3),
    )
    kwargs[field] = torch.ones(2, 4)

    with pytest.raises(ValueError, match=field):
        ComparisonView(**kwargs)


def test_invalid_root_shape():
    with pytest.raises(ValueError, match="root_index"):
        make_view(root_index=torch.tensor([0]))


@pytest.mark.parametrize("roots", [
    [-1, 0],
    [0, 3],
])
def test_root_out_of_bounds(roots):
    with pytest.raises(ValueError, match="root_index"):
        make_view(root_index=torch.tensor(roots))


def test_root_boundary_indices():
    view = make_view(
        root_index=torch.tensor([0, 2])
    )

    assert view.root_index.tolist() == [0, 2]


def test_invalid_structure_shape():
    with pytest.raises(ValueError, match="structure"):
        make_view(structure=torch.zeros(2, 3, 4))


# --------------------------------------------------
# 2. SimilarityResult
# --------------------------------------------------

def test_similarity_result_valid():
    distance = torch.ones(2, 3, 4)
    score = -distance

    result = SimilarityResult(
        geometry="sqeuclidean",
        distance=distance,
        score=score,
    )

    assert result.geometry == "sqeuclidean"
    assert result.distance.shape == (2, 3, 4)
    assert result.score.shape == (2, 3, 4)
    assert result.components == {}
    assert result.transport is None


def test_similarity_result_mismatched_shapes():
    with pytest.raises(ValueError, match="share a shape"):
        SimilarityResult(
            geometry="test",
            distance=torch.ones(2, 3, 4),
            score=torch.ones(2, 3, 5),
        )


def test_similarity_result_invalid_dimensions():
    with pytest.raises(ValueError, match="must be"):
        SimilarityResult(
            geometry="test",
            distance=torch.ones(2, 3),
            score=torch.ones(2, 3),
        )


def test_similarity_result_independent_defaults():
    a = SimilarityResult(
        "test", torch.ones(1, 1, 1), torch.ones(1, 1, 1)
    )
    b = SimilarityResult(
        "test", torch.ones(1, 1, 1), torch.ones(1, 1, 1)
    )

    a.components["extra"] = torch.tensor(1.0)

    assert b.components == {}


def test_dataclasses_are_frozen():
    view = make_view()
    result = SimilarityResult(
        "test", torch.ones(1, 1, 1), torch.ones(1, 1, 1)
    )

    with pytest.raises(FrozenInstanceError):
        view.root_index = torch.tensor([0, 0])

    with pytest.raises(FrozenInstanceError):
        result.geometry = "other"


# --------------------------------------------------
# 3. reshape_pairs
# --------------------------------------------------

def test_reshape_pairs_class_major():
    flat = torch.arange(12).reshape(2, 6)

    result = reshape_pairs(
        flat, num_classes=2, k_per_class=3
    )

    expected = torch.tensor([
        [[0, 1, 2], [3, 4, 5]],
        [[6, 7, 8], [9, 10, 11]],
    ])

    assert result.shape == (2, 2, 3)
    torch.testing.assert_close(result, expected)


def test_reshape_pairs_invalid_count():
    flat = torch.ones(2, 5)

    with pytest.raises(ValueError, match="expected 6"):
        reshape_pairs(flat, num_classes=2, k_per_class=3)

def test_reshape_pairs_preserves_gradients():
    flat = torch.arange(
        6.0, dtype=torch.float64
    ).reshape(1, 6).requires_grad_()

    result = reshape_pairs(flat, 2, 3)
    result.sum().backward()

    assert flat.grad is not None
    torch.testing.assert_close(
        flat.grad, torch.ones_like(flat)
    )


# --------------------------------------------------
# 4. PairDistanceMixin and Similarity Protocol
# --------------------------------------------------

class ToySimilarity(PairDistanceMixin):
    """Minimal geometry for testing the base interface."""

    geometry = "toy"

    def to_score(self, distance):
        return -distance

    def __call__(
        self, instance, prototype, *,
        num_classes, k_per_class,
    ):
        assert num_classes == 1
        assert k_per_class == 1

        a = instance.node_embeddings
        b = prototype.node_embeddings

        distance = ((a - b) ** 2).sum().reshape(1, 1, 1)

        return SimilarityResult(
            geometry=self.geometry,
            distance=distance,
            score=self.to_score(distance),
        )


def test_pair_distance_mixin():
    a = ComparisonView(
        node_embeddings=torch.tensor([[[1., 2.]]]),
        node_validity=torch.tensor([[True]]),
        node_mass=torch.tensor([[1.]]),
    )
    b = ComparisonView(
        node_embeddings=torch.tensor([[[3., 4.]]]),
        node_validity=torch.tensor([[True]]),
        node_mass=torch.tensor([[1.]]),
    )

    distance = ToySimilarity().pair_distance(a, b)

    assert distance.ndim == 0
    torch.testing.assert_close(distance, torch.tensor(8.0))


def test_pair_distance_rejects_batches():
    a = make_view(n_graphs=2)
    b = make_view(n_graphs=1)

    with pytest.raises(ValueError, match="exactly one"):
        ToySimilarity().pair_distance(a, b)


def test_similarity_protocol():
    assert isinstance(ToySimilarity(), Similarity)

