import math

import pytest
import torch
from torch.nn import functional as F

from prototrim2.model.aggregation import (
    AGGREGATORS,
    MeanAggregator,
    LearnedNonnegativeLinearPredictor,
    NormalizedWeightAggregator,
    PredictionOutput,
    build_aggregator,
    softplus_inverse,
)

DTYPE = torch.float64

def t(x, *, grad=False):
    return torch.tensor(x, dtype=DTYPE, requires_grad=grad)


def test_mean_hand_calculation_and_softmax():
    s = t([[[1, 3], [2, 6]], [[-2, 2], [4, 8]]])
    model = MeanAggregator(2, 2)
    out = model(s)
    expected = t([[2, 4], [0, 6]])
    torch.testing.assert_close(out.class_scores, expected)
    torch.testing.assert_close(out.weights, torch.full_like(s, 0.5))
    torch.testing.assert_close(out.attribution, 0.5 * s)
    torch.testing.assert_close(out.probabilities, expected.softmax(dim=-1))
    torch.testing.assert_close(out.predictions, expected.argmax(dim=-1))
    assert list(model.parameters()) == []


def test_mean_exclusion_is_example_specific():
    s = t([[[2, 8]], [[2, 8]]])
    exclude = torch.tensor([[[True, False]], [[False, True]]])
    out = MeanAggregator(1, 2)(s, exclude)
    torch.testing.assert_close(out.weights, t([[[0, 1]], [[1, 0]]]))
    torch.testing.assert_close(out.class_scores, t([[8], [2]]))
    torch.testing.assert_close(out.attribution, t([[[0, 8]], [[2, 0]]]))


def test_mean_all_excluded_returns_zero():
    s = t([[[10], [2]]])
    exclude = torch.tensor([[[True], [False]]])
    out = MeanAggregator(2, 1)(s, exclude)
    torch.testing.assert_close(out.class_scores, t([[0, 2]]))
    assert torch.isfinite(out.probabilities).all()


@pytest.mark.parametrize("cls", [LearnedNonnegativeLinearPredictor, NormalizedWeightAggregator])
def test_learned_initialization_equals_mean(cls):
    s = t([[[1, 3], [2, 6]]])
    model = cls(2, 2).double()
    out = model(s)
    torch.testing.assert_close(out.class_scores, MeanAggregator(2, 2)(s).class_scores)
    torch.testing.assert_close(out.weights, t([[0.5, 0.5], [0.5, 0.5]]))
    torch.testing.assert_close(model.bias, t([0, 0]))


def test_nonnegative_manual_weights_and_bias():
    model = LearnedNonnegativeLinearPredictor(2, 2).double()
    with torch.no_grad():
        model.alpha.copy_(t([[softplus_inverse(2), softplus_inverse(1)],
                             [softplus_inverse(0.5), softplus_inverse(1.5)]]))
        model.bias.copy_(t([0.5, -1]))
    out = model(t([[[2, -1], [1, 3]]]))
    torch.testing.assert_close(out.weights, t([[2, 1], [0.5, 1.5]]))
    torch.testing.assert_close(out.attribution, t([[[4, -1], [0.5, 4.5]]]))
    torch.testing.assert_close(out.class_scores, t([[3.5, 4]]))
    assert (out.weights >= 0).all()


def test_nonnegative_exclusion_does_not_renormalize():
    model = LearnedNonnegativeLinearPredictor(1, 2).double()
    s = t([[[2, 8]]])
    exclude = torch.tensor([[[True, False]]])
    out = model(s, exclude)
    torch.testing.assert_close(out.weights, t([[[0, 0.5]]]))
    torch.testing.assert_close(out.class_scores, t([[4]]))


def test_normalized_manual_softmax_weights_and_bias():
    model = NormalizedWeightAggregator(2, 2).double()
    with torch.no_grad():
        model.alpha.copy_(t([[0, math.log(3)],
                             [math.log(2), 0]]))
        model.bias.copy_(t([0.5, -1]))
    out = model(t([[[2, 6], [4, 10]]]))
    torch.testing.assert_close(out.weights, t([[0.25, 0.75], [2/3, 1/3]]))
    torch.testing.assert_close(out.class_scores, t([[5.5, 5]]))
    torch.testing.assert_close(out.probabilities, out.class_scores.softmax(-1))


def test_normalized_exclusion_renormalizes_per_example():
    model = NormalizedWeightAggregator(1, 2).double()
    with torch.no_grad():
        model.alpha.copy_(t([[0, math.log(3)]]))
    s = t([[[2, 8]], [[2, 8]]])
    exclude = torch.tensor([[[True, False]], [[False, True]]])
    out = model(s, exclude)
    assert out.weights.shape == (2, 1, 2)
    torch.testing.assert_close(out.weights, t([[[0, 1]], [[1, 0]]]))
    torch.testing.assert_close(out.class_scores, t([[8], [2]]))


@pytest.mark.parametrize("cls", [MeanAggregator, LearnedNonnegativeLinearPredictor, NormalizedWeightAggregator])
def test_all_excluded_class_finite_and_correct(cls):
    model = cls(2, 1).double()
    if hasattr(model, 'bias'):
        with torch.no_grad():
            model.bias.copy_(t([0.5, -1]))
    s = t([[[10], [2]]])
    exclude = torch.tensor([[[True], [False]]])
    out = model(s, exclude)
    expected = t([[0, 2]]) if not hasattr(model, 'bias') else t([[0.5, 1]])
    torch.testing.assert_close(out.class_scores, expected)
    torch.testing.assert_close(out.attribution[0, 0], t([0]))
    torch.testing.assert_close(out.weights[0, 0], t([0]))
    assert torch.isfinite(out.probabilities).all()


@pytest.mark.parametrize("cls", [MeanAggregator, LearnedNonnegativeLinearPredictor, NormalizedWeightAggregator])
@pytest.mark.parametrize("use_exclude", [False, True])
def test_attribution_exactly_decomposes_scores(cls, use_exclude):
    model = cls(2, 2).double()
    s = t([[[1, 3], [4, 7]], [[2, 6], [-1, 2]]])
    exclude = torch.tensor([[[False, True], [True, False]],
                            [[False, False], [True, True]]]) if use_exclude else None
    out = model(s, exclude)
    reconstructed = out.attribution.sum(-1)
    if hasattr(model, 'bias'):
        reconstructed = reconstructed + model.bias[None, :]
    torch.testing.assert_close(out.class_scores, reconstructed)
    if exclude is not None:
        assert torch.all(out.attribution[exclude] == 0)
        assert torch.all(out.weights.expand_as(s)[exclude] == 0)
    assert out.predictions.dtype == torch.long


@pytest.mark.parametrize("cls", [MeanAggregator, LearnedNonnegativeLinearPredictor, NormalizedWeightAggregator])
def test_gradient_and_excluded_slot_gradient(cls):
    model = cls(2, 2).double()
    s = t([[[1, 3], [2, 6]]], grad=True)
    exclude = torch.tensor([[[True, False], [False, False]]])
    out = model(s, exclude)
    out.class_scores.sum().backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    assert s.grad[0, 0, 0] == 0
    assert s.grad[0, 0, 1] > 0
    if hasattr(model, 'alpha'):
        assert model.alpha.grad is not None and torch.isfinite(model.alpha.grad).all()
        assert model.alpha.grad[0, 0] == 0
        assert model.alpha.grad[1].abs().sum() > 0
        assert model.bias.grad is not None


@pytest.mark.parametrize("cls", [MeanAggregator, LearnedNonnegativeLinearPredictor, NormalizedWeightAggregator])
def test_invalid_shapes_and_no_mutation(cls):
    model = cls(2, 2).double()
    bad = t([[[1, 2]]])
    with pytest.raises(ValueError, match="expected similarities"):
        model(bad)
    s = t([[[1, 2], [3, 4]]])
    original = s.clone()
    with pytest.raises(ValueError, match="exclude must have shape"):
        model(s, torch.zeros(1, 2, 1, dtype=torch.bool))
    model(s, torch.tensor([[[True, False], [False, True]]]))
    torch.testing.assert_close(s, original)


def test_softplus_inverse_and_invalid_input():
    for w in [0.1, 0.5, 1.0, 3.0]:
        a = softplus_inverse(w)
        torch.testing.assert_close(F.softplus(t(a)), t(w))
    with pytest.raises(ValueError):
        softplus_inverse(0)
    with pytest.raises(ValueError):
        softplus_inverse(-1)


def test_builder_and_contract():
    for key, cls in AGGREGATORS.items():
        assert isinstance(build_aggregator(key, 2, 3), cls)
    with pytest.raises(ValueError, match="unknown aggregation"):
        build_aggregator('invalid', 2, 3)
    assert PredictionOutput.__dataclass_fields__.keys() == {
        'weights', 'attribution', 'class_scores', 'probabilities', 'predictions'
    }
