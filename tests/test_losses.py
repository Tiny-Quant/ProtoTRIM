import math

import pytest
import torch

from prototrim2.config import RetentionLossConfig, ScheduleConfig
from prototrim2.model.losses import (
    bernoulli_kl_loss,
    build_role_loss,
    evaluate_schedule,
    probability_mass_loss,
)

DTYPE = torch.float64


def constant(value):
    return ScheduleConfig(type="constant", value=value)


@pytest.mark.parametrize(
    ("schedule", "epoch", "expected"),
    [
        (constant(0.7), 1, 0.7),
        (constant(0.7), 30, 0.7),
        (ScheduleConfig(type="linear", start=0.2, end=0.8,
                        start_epoch=2, end_epoch=8), 1, 0.2),
        (ScheduleConfig(type="linear", start=0.2, end=0.8,
                        start_epoch=2, end_epoch=8), 5, 0.5),
        (ScheduleConfig(type="linear", start=0.2, end=0.8,
                        start_epoch=2, end_epoch=8), 10, 0.8),
        (ScheduleConfig(type="step", points=(
            {"epoch": 1, "value": 0.1},
            {"epoch": 4, "value": 0.6},
        )), 3, 0.1),
        (ScheduleConfig(type="step", points=(
            {"epoch": 1, "value": 0.1},
            {"epoch": 4, "value": 0.6},
        )), 4, 0.6),
    ],
)
def test_schedule_matches_hand_calculation(schedule, epoch, expected):
    assert evaluate_schedule(schedule, epoch) == pytest.approx(expected)


def test_schedule_requires_one_based_epoch():
    with pytest.raises(ValueError, match="one-based"):
        evaluate_schedule(constant(1.0), 0)


def test_probability_mass_is_mean_of_per_graph_fractions():
    # Graph 0: (0.2 + 0.6) / 2 = 0.4; graph 1: 0.8 / 1 = 0.8.
    # The two graphs are weighted equally, despite differing edge counts.
    p = torch.tensor([[0.2, 0.6, 0.99], [0.8, 0.1, 0.1]], dtype=DTYPE)
    valid = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=DTYPE)
    actual = probability_mass_loss(p, valid)
    torch.testing.assert_close(actual, torch.tensor(0.6, dtype=DTYPE))


def test_probability_mass_gradients_respect_graphs_and_padding():
    p = torch.tensor([[0.2, 0.6], [0.8, 0.3]], dtype=DTYPE, requires_grad=True)
    valid = torch.tensor([[1, 1], [1, 0]], dtype=DTYPE)
    probability_mass_loss(p, valid).backward()
    expected = torch.tensor([[0.25, 0.25], [0.5, 0.0]], dtype=DTYPE)
    torch.testing.assert_close(p.grad, expected)


def test_bernoulli_kl_matches_hand_calculation():
    p = torch.tensor([[0.2, 0.8, 0.99], [0.6, 0.1, 0.1]], dtype=DTYPE)
    valid = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=DTYPE)
    prior = 0.5

    def kl(q):
        return q * math.log(q / prior) + (1 - q) * math.log((1 - q) / (1 - prior))

    expected = ((kl(0.2) + kl(0.8)) / 2 + kl(0.6)) / 2
    torch.testing.assert_close(
        bernoulli_kl_loss(p, valid, prior),
        torch.tensor(expected, dtype=DTYPE),
    )


def test_bernoulli_kl_is_zero_at_prior_and_finite_at_boundaries():
    p = torch.full((2, 3), 0.5, dtype=DTYPE)
    valid = torch.ones_like(p)
    torch.testing.assert_close(
        bernoulli_kl_loss(p, valid, 0.5), torch.zeros((), dtype=DTYPE)
    )
    boundary = torch.tensor([[0.0, 1.0]], dtype=DTYPE)
    assert torch.isfinite(bernoulli_kl_loss(boundary, torch.ones_like(boundary), 0.5))


def test_bernoulli_kl_gradients_match_derivative_and_ignore_padding():
    p = torch.tensor([[0.2, 0.7, 0.9]], dtype=DTYPE, requires_grad=True)
    valid = torch.tensor([[1, 1, 0]], dtype=DTYPE)
    prior = 0.4
    bernoulli_kl_loss(p, valid, prior).backward()

    # d KL(Bern(p) || Bern(r)) / dp = log[p(1-r) / (r(1-p))].
    expected = torch.tensor([
        [math.log(0.2 * 0.6 / (0.4 * 0.8)) / 2,
         math.log(0.7 * 0.6 / (0.4 * 0.3)) / 2,
         0.0]
    ], dtype=DTYPE)
    torch.testing.assert_close(p.grad, expected)


def test_no_role_loss_returns_no_callable():
    loss_fn, diagnostics = build_role_loss(None, epoch=1)
    assert loss_fn is None
    assert diagnostics == {"type": "none", "weight": 0.0}


def test_probability_mass_role_loss_applies_scheduled_weight():
    config = RetentionLossConfig(
        type="probability_mass",
        weight=ScheduleConfig(type="linear", start=0.0, end=2.0,
                              start_epoch=1, end_epoch=3),
    )
    loss_fn, diagnostics = build_role_loss(config, epoch=2)
    p = torch.tensor([[0.25, 0.75]], dtype=DTYPE)
    valid = torch.ones_like(p)
    assert loss_fn is not None
    torch.testing.assert_close(loss_fn(p, valid), torch.tensor(0.5, dtype=DTYPE))
    assert diagnostics == {"type": "probability_mass", "weight": 1.0}


def test_bernoulli_kl_role_loss_uses_scheduled_weight_and_target():
    config = RetentionLossConfig(
        type="bernoulli_kl",
        weight=constant(3.0),
        target=ScheduleConfig(type="step", points=(
            {"epoch": 1, "value": 0.5},
            {"epoch": 4, "value": 0.25},
        )),
    )
    loss_fn, diagnostics = build_role_loss(config, epoch=4)
    p = torch.tensor([[0.5, 0.5]], dtype=DTYPE)
    valid = torch.ones_like(p)
    assert loss_fn is not None
    expected = 3.0 * (0.5 * math.log(0.5 / 0.25)
                      + 0.5 * math.log(0.5 / 0.75))
    torch.testing.assert_close(loss_fn(p, valid), torch.tensor(expected, dtype=DTYPE))
    assert diagnostics == {"type": "bernoulli_kl", "weight": 3.0, "target": 0.25}


@pytest.mark.parametrize("fn", [
    lambda p, valid: probability_mass_loss(p, valid),
    lambda p, valid: bernoulli_kl_loss(p, valid, 0.5),
])
def test_losses_reject_mismatched_shapes(fn):
    with pytest.raises(ValueError, match="share a shape"):
        fn(torch.ones(1, 2), torch.ones(1, 3))
