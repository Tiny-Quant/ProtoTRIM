import pytest
import torch

from prototrim2.prototype_losses import (
    clustering_loss,
    diversity_loss,
    nearest_wrong_class_distance,
    pooled_embedding_distance,
    separation_loss,
    separation_within_margin_fraction,
)

DTYPE = torch.float64


def example_distances(*, requires_grad=False):
    # [example, class, prototype slot]
    distance = torch.tensor(
        [
            [[0.8, 0.2], [0.3, 0.9]],  # y=0; closest own=0.2, wrong=0.3
            [[0.1, 0.7], [0.4, 0.5]],  # y=1; closest own=0.4, wrong=0.1
        ],
        dtype=DTYPE,
        requires_grad=requires_grad,
    )
    labels = torch.tensor([0, 1], dtype=torch.long)
    return distance, labels


def test_clustering_is_mean_nearest_own_class_distance():
    distance, labels = example_distances(requires_grad=True)

    loss = clustering_loss(distance, labels)
    torch.testing.assert_close(loss, torch.tensor(0.3, dtype=DTYPE))

    loss.backward()
    expected_gradient = torch.zeros_like(distance)
    expected_gradient[0, 0, 1] = 0.5  # nearest own-class slot of example 0
    expected_gradient[1, 1, 0] = 0.5  # nearest own-class slot of example 1
    torch.testing.assert_close(distance.grad, expected_gradient)


def test_nearest_wrong_class_ignores_all_own_class_slots():
    distance, labels = example_distances()
    actual = nearest_wrong_class_distance(distance, labels)
    torch.testing.assert_close(actual, torch.tensor([0.3, 0.1], dtype=DTYPE))


def test_separation_is_a_margin_hinge():
    distance, labels = example_distances()

    # With margin=0.25: relu(0.25-0.3)=0 and relu(0.25-0.1)=0.15
    actual = separation_loss(distance, labels, margin=0.25)
    torch.testing.assert_close(actual, torch.tensor(0.075, dtype=DTYPE))
    assert separation_within_margin_fraction(distance, labels, margin=0.25) == 0.5


def test_separation_gradient_only_hits_violating_wrong_class_slot():
    distance, labels = example_distances(requires_grad=True)
    separation_loss(distance, labels, margin=0.25).backward()

    expected_gradient = torch.zeros_like(distance)
    expected_gradient[1, 0, 0] = -0.5  # only the second example violates margin
    torch.testing.assert_close(distance.grad, expected_gradient)


def test_separation_has_zero_gradient_when_margin_satisfied():
    distance, labels = example_distances(requires_grad=True)
    loss = separation_loss(distance, labels, margin=0.05)
    torch.testing.assert_close(loss, torch.tensor(0.0, dtype=DTYPE))
    loss.backward()
    torch.testing.assert_close(distance.grad, torch.zeros_like(distance))
    assert separation_within_margin_fraction(distance, labels, margin=0.05) == 0.0


def test_diversity_penalizes_only_within_class_pairs():
    # Class 0 cosine: 0.8 -> penalty 0.8-0.5 = 0.3
    # Class 1 cosine: 0.0 -> penalty 0
    # Cross-class cosine may equal 1.0, but must not be penalized.
    embeddings = torch.tensor(
        [[1.0, 0.0], [0.8, 0.6], [1.0, 0.0], [0.0, 1.0]], dtype=DTYPE
    )
    classes = torch.tensor([0, 0, 1, 1])
    actual = diversity_loss(embeddings, classes, s_max=0.5)
    torch.testing.assert_close(actual, torch.tensor(0.3, dtype=DTYPE))


def test_diversity_gradient_and_no_within_class_pairs():
    embeddings = torch.tensor(
        [[1.0, 0.0], [0.6, 0.8]], dtype=DTYPE, requires_grad=True
    )
    loss = diversity_loss(embeddings, torch.tensor([0, 0]), s_max=0.2)
    torch.testing.assert_close(loss, torch.tensor(0.4, dtype=DTYPE))
    loss.backward()
    assert embeddings.grad is not None
    assert torch.isfinite(embeddings.grad).all()
    assert embeddings.grad.abs().sum() > 0

    # No class has two prototypes: there are no eligible pairwise penalties.
    solo = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=DTYPE)
    torch.testing.assert_close(
        diversity_loss(solo, torch.tensor([0, 1]), s_max=0.2),
        torch.tensor(0.0, dtype=DTYPE),
    )


def test_pooled_squared_euclidean_distances_and_class_major_order():
    instances = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=DTYPE)
    prototypes = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=DTYPE
    )
    actual = pooled_embedding_distance(instances, prototypes, num_classes=2, k_per_class=2)
    expected = torch.tensor(
        [[[0.0, 2.0], [4.0, 2.0]], [[2.0, 0.0], [2.0, 4.0]]], dtype=DTYPE
    )
    assert actual.shape == (2, 2, 2)
    torch.testing.assert_close(actual, expected)


def test_pooled_distance_gradient():
    instance = torch.tensor([[1.0, 2.0]], dtype=DTYPE, requires_grad=True)
    prototype = torch.tensor([[0.0, 0.0]], dtype=DTYPE, requires_grad=True)

    distance = pooled_embedding_distance(instance, prototype, 1, 1)
    torch.testing.assert_close(distance[0, 0, 0], torch.tensor(5.0, dtype=DTYPE))
    distance.sum().backward()
    torch.testing.assert_close(instance.grad, torch.tensor([[2.0, 4.0]], dtype=DTYPE))
    torch.testing.assert_close(prototype.grad, torch.tensor([[-2.0, -4.0]], dtype=DTYPE))


def test_invalid_distance_shapes_and_nonpositive_margin():
    distance, labels = example_distances()
    with pytest.raises(ValueError, match="distance must be"):
        clustering_loss(distance[0], labels)
    with pytest.raises(ValueError, match="one class per example"):
        clustering_loss(distance, labels[:1])
    with pytest.raises(ValueError, match="margin must be positive"):
        separation_loss(distance, labels, margin=0.0)
    with pytest.raises(ValueError, match="at least two classes"):
        nearest_wrong_class_distance(distance[:, :1, :], torch.zeros(2, dtype=torch.long))
