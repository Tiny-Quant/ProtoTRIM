
import pytest
import torch

from prototrim2.training.optim import OptimizerStateError, StateSafeAdam


def _reference_adam_step(theta, grad, m, v, step, *, lr, weight_decay=0.0,
                         beta1=0.9, beta2=0.999, eps=1e-8):
    """Scalar/vector Adam, calculated independently in float64."""
    p = theta.double()
    g = grad.double() + weight_decay * p
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g.square()
    m_hat = m / (1 - beta1**step)
    v_hat = v / (1 - beta2**step)
    updated = p - lr * m_hat / (v_hat.sqrt() + eps)
    return updated.float(), m, v


def test_first_adam_step_matches_equations():
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    optimizer = StateSafeAdam([p], lr=0.003, weight_decay=0.0)
    grad = torch.tensor([0.25, -0.5])
    before = p.detach().clone()
    p.grad = grad.clone()

    expected, m, v = _reference_adam_step(
        before, grad, torch.zeros(2, dtype=torch.float64),
        torch.zeros(2, dtype=torch.float64), 1, lr=0.003,
    )
    optimizer.step()

    torch.testing.assert_close(p.detach(), expected, rtol=0, atol=1e-7)
    torch.testing.assert_close(optimizer.state[p]["exp_avg"], m, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(optimizer.state[p]["exp_avg_sq"], v, rtol=1e-14, atol=1e-14)
    assert optimizer.state[p]["step"] == 1
    assert optimizer.updates_applied == 1


def test_two_steps_match_bias_correction_and_weight_decay():
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    optimizer = StateSafeAdam([p], lr=0.01, weight_decay=0.1)
    expected = p.detach().clone()
    m = torch.zeros(2, dtype=torch.float64)
    v = torch.zeros(2, dtype=torch.float64)

    for step, values in enumerate(([0.25, -0.5], [-0.7, 0.3]), start=1):
        grad = torch.tensor(values, dtype=torch.float32)
        expected, m, v = _reference_adam_step(
            expected, grad, m, v, step, lr=0.01, weight_decay=0.1,
        )
        p.grad = grad.clone()
        optimizer.step()
        torch.testing.assert_close(p.detach(), expected, rtol=0, atol=1e-7)

    assert optimizer.state[p]["step"] == 2
    assert optimizer.updates_applied == 2
    assert optimizer.state[p]["exp_avg_sq"].dtype == torch.float64


def test_large_finite_gradient_keeps_moments_finite_and_updates_parameter():
    p = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    optimizer = StateSafeAdam([p], lr=0.01)
    p.grad = torch.tensor([1e21], dtype=torch.float32)
    optimizer.step()

    assert torch.isfinite(optimizer.state[p]["exp_avg_sq"]).all()
    assert p.item() == pytest.approx(0.99, abs=1e-7)
    assert optimizer.updates_applied == 1


def test_nonfinite_gradient_fails_loudly():
    p = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    optimizer = StateSafeAdam([p], lr=0.01)
    p.grad = torch.tensor([float("nan")], dtype=torch.float32)

    with pytest.raises(OptimizerStateError, match="non-finite gradient"):
        optimizer.step()
    assert p.item() == 1.0
    assert optimizer.updates_applied == 0
