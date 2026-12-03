import math

import pytest
import torch

from prototrim2.feature_selection import ConditionalFeatureSelector


def make_selector(*, input_dim=2, num_features=3, init_retention=0.9):
    return ConditionalFeatureSelector(
        input_dim=input_dim,
        num_features=num_features,
        init_retention=init_retention,
    )


def set_constant_logits(selector, values):
    """Make per-feature log-alpha independent of the input context."""
    with torch.no_grad():
        selector.scorer.weight.zero_()
        selector.scorer.bias.copy_(
            torch.tensor(values, dtype=selector.scorer.bias.dtype)
        )


# 1. Initialization calibrates *nonzero probability*, not sigmoid(log-alpha).
@pytest.mark.parametrize("retention", [0.1, 0.5, 0.9])
def test_initial_nonzero_probability(retention):
    selector = make_selector(init_retention=retention).eval()
    context = torch.tensor([[0., 0.], [2., -3.]])
    result = selector(context)

    expected = torch.full((2, 3), retention)
    torch.testing.assert_close(result.nonzero_probabilities, expected, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(result.expected_l0, torch.full((2,), 3 * retention), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(result.retained_fraction, torch.full((2,), retention), atol=1e-7, rtol=1e-6)
    assert torch.count_nonzero(selector.scorer.weight) == 0


# 2. Nonzero probability matches the exact Hard-Concrete closed form.
def test_nonzero_probability_matches_equation():
    selector = make_selector().eval()
    logits = [-2., 0., 1.]
    set_constant_logits(selector, logits)

    result = selector(torch.zeros(1, 2))
    beta, gamma, zeta = 2 / 3, -0.1, 1.1
    expected = torch.tensor([
        1 / (1 + math.exp(-(a - beta * math.log(-gamma / zeta))))
        for a in logits
    ]).unsqueeze(0)
    torch.testing.assert_close(result.logits, torch.tensor([logits]))
    torch.testing.assert_close(result.nonzero_probabilities, expected, atol=1e-6, rtol=1e-6)


# 3. Expected L0 and retention fraction are calculated per example.
def test_expected_l0_is_sum_of_nonzero_probabilities():
    selector = make_selector().eval()
    with torch.no_grad():
        selector.scorer.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [1., -1.]]))
        selector.scorer.bias.zero_()

    result = selector(torch.tensor([[1., 2.], [-1., 0.]]))
    torch.testing.assert_close(result.expected_l0, result.nonzero_probabilities.sum(-1))
    torch.testing.assert_close(result.retained_fraction, result.expected_l0 / 3)
    assert result.expected_l0.shape == (2,)


# 4. The scorer is a conditional linear map: alpha = context @ W.T + b.
def test_logits_condition_on_context():
    selector = make_selector(input_dim=2, num_features=2).eval()
    with torch.no_grad():
        selector.scorer.weight.copy_(torch.tensor([[1., 2.], [-1., 3.]]))
        selector.scorer.bias.copy_(torch.tensor([0.5, -0.5]))

    context = torch.tensor([[1., 2.], [3., -1.]])
    expected = torch.tensor([[5.5, 4.5], [1.5, -6.5]])
    torch.testing.assert_close(selector(context).logits, expected)


# 5. Stochastic sample matches the logistic-noise/stretched-sigmoid formula.
def test_sample_matches_manual_hard_concrete_equation():
    selector = make_selector().train()
    set_constant_logits(selector, [-1., 0., 2.])
    context = torch.zeros((2, 2))
    seed = 31415

    result = selector(context, generator=torch.Generator().manual_seed(seed))

    generator = torch.Generator().manual_seed(seed)
    uniform = torch.rand(result.logits.shape, generator=generator, dtype=result.logits.dtype)
    eps = torch.finfo(result.logits.dtype).eps
    uniform = uniform.clamp(min=eps, max=1 - eps)
    noise = torch.log(uniform) - torch.log1p(-uniform)
    beta, gamma, zeta = selector.beta, selector.gamma, selector.zeta
    concrete = torch.sigmoid((result.logits.detach() + noise) / beta)
    expected_relaxed = (concrete * (zeta - gamma) + gamma).clamp(0., 1.)
    expected_hard = (expected_relaxed > 0).to(expected_relaxed.dtype)

    torch.testing.assert_close(result.relaxed_gates, expected_relaxed)
    torch.testing.assert_close(result.hard_st_gates, expected_hard)
    assert result.hard_st_gates.unique().tolist() in ([0.], [1.], [0., 1.])


# 6. ST estimator is hard on forward, but has exactly the relaxed derivative.
def test_straight_through_backward_is_relaxed_backward():
    selector = make_selector(num_features=6).train()
    set_constant_logits(selector, [0.] * 6)
    result = selector(torch.zeros(2, 2), generator=torch.Generator().manual_seed(7))

    expected_hard = (result.relaxed_gates > 0).to(result.relaxed_gates.dtype)
    torch.testing.assert_close(result.hard_st_gates, expected_hard)
    st_gradient = torch.autograd.grad(
        result.hard_st_gates.sum(), result.logits, retain_graph=True
    )[0]
    relaxed_gradient = torch.autograd.grad(
        result.relaxed_gates.sum(), result.logits
    )[0]
    torch.testing.assert_close(st_gradient, relaxed_gradient)
    assert torch.count_nonzero(st_gradient) > 0


# 7. Median-based deterministic gate is NOT a top-k rule or p > 0.5.
def test_deterministic_gates_match_stretched_median():
    selector = make_selector().eval()
    set_constant_logits(selector, [-5., -2., 2.])
    result = selector(torch.zeros(1, 2))

    median = torch.sigmoid(result.logits / selector.beta)
    expected_soft = (median * (selector.zeta - selector.gamma) + selector.gamma).clamp(0, 1)
    expected_hard = expected_soft > 0
    torch.testing.assert_close(result.relaxed_gates, expected_soft)
    torch.testing.assert_close(result.hard_deterministic_gates, expected_hard)
    torch.testing.assert_close(result.hard_st_gates, expected_hard.to(result.logits.dtype))
    assert expected_hard.tolist() == [[False, False, True]]
    assert result.nonzero_probabilities[0, 1] > 0  # Nonzero probability need not imply selected median.


# 8. Selection of *zero* features is valid.
def test_deterministic_selection_can_be_empty():
    selector = make_selector(num_features=4).eval()
    set_constant_logits(selector, [-20.] * 4)
    result = selector(torch.zeros(1, 2))
    assert not result.hard_deterministic_gates.any()
    assert result.hard_st_gates.sum().item() == 0
    assert result.expected_l0.item() > 0  # Probability mass exists although median is zero.


# 9. Deterministic mode overrides the module's train/eval flag and uses no RNG.
def test_deterministic_override_does_not_consume_random_generator():
    selector = make_selector().train()
    context = torch.zeros(1, 2)
    rng = torch.Generator().manual_seed(1234)
    control = torch.Generator().manual_seed(1234)
    train_flag_override = selector(context, generator=rng, deterministic=True)
    normal_eval = selector.eval()(context)
    torch.testing.assert_close(train_flag_override.relaxed_gates, normal_eval.relaxed_gates)
    torch.testing.assert_close(torch.rand(4, generator=rng), torch.rand(4, generator=control))


# 10. Fixed generator seeds make stochastic gates reproducible.
def test_seeded_sampling_is_reproducible():
    selector = make_selector(num_features=8).train()
    context = torch.zeros(4, 2)
    a = selector(context, generator=torch.Generator().manual_seed(42))
    b = selector(context, generator=torch.Generator().manual_seed(42))
    c = selector(context, generator=torch.Generator().manual_seed(43))
    torch.testing.assert_close(a.relaxed_gates, b.relaxed_gates)
    assert not torch.equal(a.relaxed_gates, c.relaxed_gates)


# 11. Analytic expected-L0 penalty sends gradients to scorer and context.
def test_expected_l0_gradient_matches_derivative():
    selector = make_selector(num_features=2)
    with torch.no_grad():
        selector.scorer.weight.copy_(torch.tensor([[1., 0.], [0., 1.]]))
        selector.scorer.bias.zero_()
    context = torch.tensor([[0.5, -1.]], requires_grad=True)
    result = selector(context, deterministic=True)

    gradient = torch.autograd.grad(result.expected_l0.sum(), result.logits, retain_graph=True)[0]
    pi = result.nonzero_probabilities
    torch.testing.assert_close(gradient, pi * (1 - pi))

    result.expected_l0.sum().backward()
    assert selector.scorer.weight.grad is not None
    assert selector.scorer.weight.grad.abs().sum() > 0
    assert context.grad is not None
    assert context.grad.abs().sum() > 0


# 12. Relaxed training gate gradients reach the conditional scorer.
def test_relaxed_gate_gradients_reach_scorer():
    selector = make_selector(num_features=8).train()
    with torch.no_grad():
        selector.scorer.weight.fill_(0.1)
        selector.scorer.bias.zero_()
    context = torch.tensor([[0.3, 0.8]], requires_grad=True)
    result = selector(context, generator=torch.Generator().manual_seed(19))
    result.relaxed_gates.sum().backward()
    assert selector.scorer.weight.grad is not None
    assert selector.scorer.weight.grad.abs().sum() > 0
    assert context.grad is not None
    assert context.grad.abs().sum() > 0


# 13. Output shape and data type contracts.
def test_output_shapes_and_dtypes():
    selector = make_selector(input_dim=5, num_features=7).eval()
    out = selector(torch.zeros(3, 5))
    for name in ("logits", "nonzero_probabilities", "relaxed_gates", "hard_st_gates", "hard_deterministic_gates"):
        assert getattr(out, name).shape == (3, 7)
    assert out.hard_deterministic_gates.dtype == torch.bool
    assert out.expected_l0.shape == (3,)
    assert out.retained_fraction.shape == (3,)
    assert out.parameters is out.logits


# 14. Hard-Concrete constants and scorer survive save/restore.
def test_state_dict_round_trip():
    selector = ConditionalFeatureSelector(2, 3, init_retention=0.8, beta=0.5, gamma=-0.2, zeta=1.3).eval()
    with torch.no_grad():
        selector.scorer.weight.fill_(0.25)
    restored = make_selector().eval()
    restored.load_state_dict(selector.state_dict())
    x = torch.tensor([[0.5, -0.2]])
    torch.testing.assert_close(restored(x).nonzero_probabilities, selector(x).nonzero_probabilities)
    for name in ("beta", "gamma", "zeta", "init_retention"):
        torch.testing.assert_close(getattr(restored, name), getattr(selector, name))


# 15. Malformed constructor parameters and input dimensions are rejected.
@pytest.mark.parametrize("params", [
    {"input_dim": 0}, {"num_features": 0}, {"init_retention": 0.},
    {"init_retention": 1.}, {"beta": 0.}, {"gamma": 0.}, {"zeta": 1.},
])
def test_invalid_hyperparameters(params):
    options = {"input_dim": 2, "num_features": 3, **params}
    with pytest.raises(ValueError):
        ConditionalFeatureSelector(**options)


@pytest.mark.parametrize("context", [torch.zeros(2), torch.zeros(2, 4), torch.zeros(2, 2, 1)])
def test_invalid_context_shape(context):
    with pytest.raises(ValueError):
        make_selector()(context)
