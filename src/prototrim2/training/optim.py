"""State-safe first-order optimizers for ProtoTRIM2 (numerical correctness only).

PyTorch's ``Adam`` and ``RMSprop`` keep their squared-gradient state in the
parameter dtype (float32). A finite gradient above about 1.8e19 squares to
``inf``; the update for that coordinate then becomes exactly zero and training
continues silently frozen (verified: ``exp_avg_sq = inf`` and a zero step for
``g = 1e21``). ``SGD`` with momentum has no squared state and needs no change.

These classes reproduce the PyTorch update equations exactly (same bias
correction, same epsilon placement, same L2 weight-decay convention) and differ
only in arithmetic:

* optimizer state is stored in float64;
* the update is computed in float64 and cast once to the parameter dtype;
* failures are explicit: a non-finite gradient, non-finite state, or non-finite
  update raises ``OptimizerStateError``. No step is skipped silently.

Nothing here changes the model, the losses, or the parameter values produced by
ordinary (non-overflowing) steps.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer


class OptimizerStateError(RuntimeError):
    """A gradient, optimizer state or parameter update is non-finite."""


def _check_finite(value: Tensor, name: str, step: int) -> None:
    if not bool(torch.isfinite(value).all()):
        raise OptimizerStateError(f"non-finite {name} at optimizer step {step}")


class _StateSafeBase(Optimizer):
    """Shared validation, float64 state handling and explicit failure checks."""

    state_dtype = torch.float64

    def __init__(self, params: Iterable[Any], defaults: dict[str, Any]) -> None:
        super().__init__(params, defaults)
        self.updates_applied = 0

    def _prepare(self, parameter: Tensor, group: dict[str, Any], name: str) -> Tensor:
        grad = parameter.grad
        if grad is None:
            raise AssertionError("parameter without gradient reached the optimizer")
        _check_finite(grad, f"gradient of {name}", self.updates_applied + 1)
        g = grad.to(self.state_dtype)
        wd = group["weight_decay"]
        if wd != 0:
            g = g + wd * parameter.detach().to(self.state_dtype)
        return g

    def _commit(self, parameter: Tensor, new_value: Tensor, name: str) -> None:
        if not bool(torch.isfinite(new_value).all()):
            step = self.updates_applied + 1
            raise OptimizerStateError(f"non-finite update of {name} at step {step}")
        with torch.no_grad():
            parameter.copy_(new_value.to(parameter.dtype))

    def health(self) -> dict[str, Any]:
        """Max absolute state values and applied-update count (for diagnostics)."""
        peaks: dict[str, float] = {}
        for group in self.param_groups:
            for parameter in group["params"]:
                for key, value in self.state.get(parameter, {}).items():
                    is_state = isinstance(value, Tensor) and value.dtype == self.state_dtype
                    if is_state and value.numel():
                        peaks[key] = max(peaks.get(key, 0.0), float(value.abs().max()))
        return {"updates_applied": self.updates_applied, "state_absmax": peaks,
                "state_dtype": str(self.state_dtype).replace("torch.", "")}


class StateSafeAdam(_StateSafeBase):
    """Adam with float64 moments; equations identical to ``torch.optim.Adam``.

    ``m <- b1 m + (1-b1) g``; ``v <- b2 v + (1-b2) g^2``;
    ``theta <- theta - lr * (m/(1-b1^t)) / (sqrt(v/(1-b2^t)) + eps)``.
    """

    def __init__(self, params: Iterable[Any], lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0) -> None:
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D401 - torch signature
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                name = str(group.get("name", "param"))
                g = self._prepare(parameter, group, name)
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(g, dtype=self.state_dtype)
                    state["exp_avg_sq"] = torch.zeros_like(g, dtype=self.state_dtype)
                state["step"] += 1
                t = state["step"]
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m.mul_(beta1).add_(g, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                _check_finite(m, f"exp_avg of {name}", t)
                _check_finite(v, f"exp_avg_sq of {name}", t)
                bias1 = 1 - beta1**t
                bias2 = 1 - beta2**t
                denom = (v.sqrt() / math.sqrt(bias2)).add_(group["eps"])
                update = (m / bias1) / denom
                new_value = parameter.detach().to(self.state_dtype) - group["lr"] * update
                self._commit(parameter, new_value, name)
        self.updates_applied += 1
        return None


class StateSafeRMSprop(_StateSafeBase):
    """RMSprop with float64 squared-gradient average; equations as ``torch.optim.RMSprop``.

    ``s <- alpha s + (1-alpha) g^2``; ``theta <- theta - lr * g / (sqrt(s) + eps)``.
    """

    def __init__(self, params: Iterable[Any], lr: float = 1e-3, alpha: float = 0.99,
                 eps: float = 1e-8, weight_decay: float = 0.0) -> None:
        super().__init__(params, dict(lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            alpha = group["alpha"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                name = str(group.get("name", "param"))
                g = self._prepare(parameter, group, name)
                state = self.state[parameter]
                if not state:
                    state["square_avg"] = torch.zeros_like(g, dtype=self.state_dtype)
                s = state["square_avg"]
                s.mul_(alpha).addcmul_(g, g, value=1 - alpha)
                _check_finite(s, f"square_avg of {name}", self.updates_applied + 1)
                update = g / (s.sqrt() + group["eps"])
                new_value = parameter.detach().to(self.state_dtype) - group["lr"] * update
                self._commit(parameter, new_value, name)
        self.updates_applied += 1
        return None


class StateSafeSGD(_StateSafeBase):
    """SGD with momentum; equations as ``torch.optim.SGD`` (dampening 0, no Nesterov).

    ``b <- mu b + g``; ``theta <- theta - lr * b``. Float64 buffer for consistency.
    """

    def __init__(self, params: Iterable[Any], lr: float = 1e-2, momentum: float = 0.9,
                 weight_decay: float = 0.0) -> None:
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            mu = group["momentum"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                name = str(group.get("name", "param"))
                g = self._prepare(parameter, group, name)
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = g.clone()
                else:
                    state["momentum_buffer"].mul_(mu).add_(g)
                b = state["momentum_buffer"]
                _check_finite(b, f"momentum_buffer of {name}", self.updates_applied + 1)
                new_value = parameter.detach().to(self.state_dtype) - group["lr"] * b
                self._commit(parameter, new_value, name)
        self.updates_applied += 1
        return None


SAFE_OPTIMIZERS: dict[str, type[_StateSafeBase]] = {
    "safe_adam": StateSafeAdam,
    "safe_rmsprop": StateSafeRMSprop,
    "safe_sgd": StateSafeSGD,
}
