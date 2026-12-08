"""Opt-in finite-value tracing for numerical-stability diagnosis (read-only).

Enabled only when the environment variable ``PROTOTRIM2_FINITE_TRACE`` names an
output directory. When unset, nothing is installed and training is unchanged.

When enabled, the tracer only *reads* tensors: it uses forward hooks, explicit
``isfinite`` checks, and post-backward/post-step parameter inspection. It does
not consume random-number state, modify outputs, alter gradients, or change the
optimizer. Expected sentinels (for example ``-inf`` logits on padded invalid
edges) are excluded by passing an explicit ``valid`` mask.

The first non-finite value on valid data is written to
``<dir>/first_event.json`` and training is halted by a ``RuntimeError`` (the
diagnostic halts; the baseline never does).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

ENV_VAR = "PROTOTRIM2_FINITE_TRACE"
NORMS_VAR = "PROTOTRIM2_FINITE_TRACE_NORMS"


class NonFiniteEvent(RuntimeError):
    """Raised to halt a traced run at the first invalid operation."""


def _stats(value: Tensor, valid: Tensor | None = None) -> dict[str, Any]:
    flat = value.detach().float().reshape(-1)
    if valid is not None:
        flat = value.detach().float()[valid.bool()].reshape(-1)
    finite = torch.isfinite(flat)
    out: dict[str, Any] = {
        "numel": int(flat.numel()),
        "nonfinite": int((~finite).sum()),
        "nan": int(torch.isnan(flat).sum()),
        "posinf": int(torch.isposinf(flat).sum()),
        "neginf": int(torch.isneginf(flat).sum()),
    }
    if flat.numel() and bool(finite.any()):
        vals = flat[finite]
        out.update({"min": float(vals.min()), "max": float(vals.max()),
                    "absmax": float(vals.abs().max())})
    return out


def _input_summary(inputs: Any) -> list[dict[str, Any]]:
    """Magnitude and float32 overflow status of each floating input (no mutation)."""
    summary = []
    for label, tensor in _tensors(inputs):
        if not tensor.dtype.is_floating_point:
            continue
        x = tensor.detach()
        finite = x[torch.isfinite(x)]
        entry: dict[str, Any] = {
            "label": label,
            "shape": list(x.shape),
            "absmax_finite": float(finite.abs().max()) if finite.numel() else None,
            "float32_sum_axis0_finite": (
                bool(torch.isfinite(x.sum(dim=0)).all()) if x.ndim >= 1 else None
            ),
            "float32_square_finite": bool(torch.isfinite(x.square()).all()),
        }
        summary.append(entry)
    return summary


def _tensors(obj: Any, prefix: str = "") -> list[tuple[str, Tensor]]:
    found: list[tuple[str, Tensor]] = []
    if isinstance(obj, Tensor):
        found.append((prefix or "tensor", obj))
    elif is_dataclass(obj) and not isinstance(obj, type):
        for item in fields(obj):
            name = f"{prefix}.{item.name}" if prefix else item.name
            found += _tensors(getattr(obj, item.name), name)
    elif isinstance(obj, dict):
        for key, item in obj.items():
            found += _tensors(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(obj, (list, tuple)):
        for index, item in enumerate(obj):
            found += _tensors(item, f"{prefix}[{index}]")
    return found


class FiniteTracer:
    """Per-run tracer. Build with :meth:`from_env`; ``None`` when disabled."""

    def __init__(self, model: nn.Module, out_dir: Path) -> None:
        self.model = model
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.out_dir / "trace.jsonl"
        self.first_event_path = self.out_dir / "first_event.json"
        self.context: dict[str, Any] = {}
        self.forward_events: list[dict[str, Any]] = []
        self._handles = []
        self.steps = 0
        self.watch_norms = os.environ.get(NORMS_VAR) == "1"
        self._pending: dict[str, dict[str, Any]] = {}
        for name, module in model.named_modules():
            if name:
                self._handles.append(module.register_forward_hook(self._hook(name)))

    @classmethod
    def from_env(cls, model: nn.Module) -> FiniteTracer | None:
        value = os.environ.get(ENV_VAR)
        if not value:
            return None
        return cls(model, Path(value))

    # -- event recording -----------------------------------------------------
    def _write(self, record: dict[str, Any]) -> None:
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")

    def _fail(self, record: dict[str, Any]) -> None:
        record = {**self.context, **record}
        self._write({"event": "nonfinite", **record})
        if not self.first_event_path.exists():
            self.first_event_path.write_text(json.dumps(record, indent=2, default=str))
        raise NonFiniteEvent(f"first invalid operation: {record.get('op')}")

    def set_context(self, **context: Any) -> None:
        self.context = context

    def _watch_norm(self, name: str, module: nn.Module, inputs: Any) -> None:
        """Record normalization amplification (forward) and input gradient (backward)."""
        x = inputs[0] if isinstance(inputs, tuple) and inputs else None
        if not isinstance(x, Tensor) or x.ndim != 2:
            return
        xd = x.detach().double()
        if isinstance(module, nn.LayerNorm):
            var = xd.var(dim=-1, unbiased=False)
        else:
            var = xd.var(dim=0, unbiased=False)
        eps = float(getattr(module, "eps", 0.0))
        amplification = (
            float(torch.rsqrt(var.min() + eps)) if var.numel() else None
        )
        record = {
            "type": type(module).__name__,
            "rows": int(x.size(0)),
            "min_var": float(var.min()) if var.numel() else None,
            "median_var": float(var.median()) if var.numel() else None,
            "eps": eps,
            "amplification_max": amplification,
            "input_absmax": float(xd.abs().max()) if xd.numel() else None,
        }
        self._pending.setdefault(name, {})["forward"] = record
        if x.requires_grad:
            def grad_hook(grad: Tensor, key: str = name) -> None:
                entry = self._pending.setdefault(key, {})
                entry["grad_input_absmax"] = float(grad.detach().abs().max())
            x.register_hook(grad_hook)

    def _hook(self, name: str):
        def hook(module: nn.Module, inputs: Any, output: Any) -> None:
            if not self.model.training:
                return
            norm_types = (nn.LayerNorm, nn.modules.batchnorm._BatchNorm)
            if self.watch_norms and isinstance(module, norm_types):
                self._watch_norm(name, module, inputs)
            for label, tensor in _tensors(output):
                if tensor.dtype.is_floating_point and not bool(torch.isfinite(tensor).all()):
                    input_bad = any(
                        not bool(torch.isfinite(t).all())
                        for _, t in _tensors(inputs)
                        if t.dtype.is_floating_point
                    )
                    self._fail({
                        "op": f"module:{name}",
                        "output": label,
                        "input_nonfinite": input_bad,
                        "stats": _stats(tensor),
                        "input_summary": _input_summary(inputs),
                    })
        return hook

    def check(self, op: str, tensor: Tensor, valid: Tensor | None = None) -> None:
        """Fail if a valid-data tensor is non-finite. Masked-out sentinels are excluded."""
        if not tensor.dtype.is_floating_point:
            return
        selected = tensor.detach()[valid.bool()] if valid is not None else tensor.detach()
        if not bool(torch.isfinite(selected).all()):
            self._fail({"op": op, "stats": _stats(tensor, valid)})

    def check_detailed(self, detailed: dict[str, Any]) -> None:
        """Check mask logits (valid edges only), probabilities and prediction tensors."""
        for role, out in (detailed.get("mask_outputs") or {}).items():
            if not out or not out.get("active"):
                continue
            valid = out.get("valid_e")
            if valid is not None:
                self.check(f"{role}.edge_logits(valid)", out["logits"], valid)
                self.check(f"{role}.edge_probability(valid)", out["p"], valid)
                self.check(f"{role}.gumbel_y(valid)", out["y"], valid)
            if out.get("feature") is not None:
                self.check(f"{role}.feature_logits", out["feature"].logits)
        prediction = detailed.get("prediction")
        if prediction is not None:
            for label, tensor in _tensors(prediction):
                self.check(f"prediction.{label}", tensor)

    def check_loss(self, loss: Tensor, components: dict[str, Tensor]) -> None:
        for name, value in components.items():
            self.check(f"loss_component:{name}", value)
        self.check("loss_total", loss)

    def check_gradients(self) -> dict[str, Any]:
        """Per-parameter gradient status, grouped by top-level module."""
        groups: dict[str, dict[str, Any]] = {}
        first_bad: str | None = None
        for name, param in self.model.named_parameters():
            group = name.split(".", 1)[0]
            entry = groups.setdefault(group, {"grad_norm_sq": 0.0, "nonfinite_params": 0,
                                              "params": 0, "max_abs": 0.0})
            entry["params"] += 1
            if param.grad is None:
                continue
            grad = param.grad.detach()
            finite = bool(torch.isfinite(grad).all())
            if not finite:
                entry["nonfinite_params"] += 1
                first_bad = first_bad or name
            else:
                entry["grad_norm_sq"] += float(grad.double().square().sum())
                peak = float(grad.abs().max()) if grad.numel() else 0.0
                entry["max_abs"] = max(entry["max_abs"], peak)
        for entry in groups.values():
            entry["grad_norm"] = math.sqrt(entry.pop("grad_norm_sq"))
        if first_bad is not None:
            self._fail({"op": f"gradient:{first_bad}", "groups": groups})
        return groups

    def check_parameters(self, optimizer: torch.optim.Optimizer, phase: str) -> None:
        for name, param in self.model.named_parameters():
            if not bool(torch.isfinite(param.detach()).all()):
                self._fail({"op": f"parameter:{name}", "phase": phase})
        for group in optimizer.param_groups:
            for param in group["params"]:
                state = optimizer.state.get(param, {})
                for key, value in state.items():
                    if (isinstance(value, Tensor) and value.dtype.is_floating_point
                            and not bool(torch.isfinite(value).all())):
                        self._fail({"op": f"optimizer_state:{key}", "phase": phase})

    def record_step(self, record: dict[str, Any]) -> None:
        self.steps += 1
        norms = self._pending
        self._pending = {}
        self._write({"event": "step", "step": self.steps, **self.context, **record,
                     **({"norms": norms} if norms else {})})
