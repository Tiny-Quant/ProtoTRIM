"""Observational mask-health and optimization diagnostics for reset A0."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torch import Tensor


def _finite_quantiles(values: np.ndarray) -> dict[str, float | None]:
    finite = values[np.isfinite(values)]
    keys = ("min", "q01", "q25", "median", "q75", "q99", "max")
    if finite.size == 0:
        return {key: None for key in keys}
    quantiles = np.quantile(finite, [0.01, 0.25, 0.5, 0.75, 0.99])
    return {
        "min": float(finite.min()),
        "q01": float(quantiles[0]),
        "q25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "q75": float(quantiles[3]),
        "q99": float(quantiles[4]),
        "max": float(finite.max()),
    }


class A0MaskHealthAccumulator:
    """Collect mask summaries from already-computed deterministic forwards."""

    def __init__(self, *, stage: str, epoch: int | None, partition: str) -> None:
        self.stage = str(stage)
        self.epoch = None if epoch is None else int(epoch)
        self.partition = str(partition)
        self.units: dict[str, dict[int, list[dict[str, Any]]]] = {
            "instance": defaultdict(list),
            "prototype": defaultdict(list),
        }
        self.prototype_seen = False

    def observe(
        self,
        mask_outputs: dict[str, Any],
        labels: Tensor,
        prototype_slots: Any,
        *,
        instance_ids: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        role_labels = {
            "instance": [int(value) for value in labels.detach().cpu().tolist()],
            "prototype": [int(slot.class_index) for slot in prototype_slots],
        }
        role_ids = {
            "instance": list(
                instance_ids or [str(i) for i in range(len(role_labels["instance"]))]
            ),
            "prototype": [str(slot.slot_id) for slot in prototype_slots],
        }
        roles = ("instance",) if self.prototype_seen else ("instance", "prototype")
        for role in roles:
            output = mask_outputs.get(role) or {}
            if not output.get("active"):
                continue
            logits = output["logits"].detach().to(torch.float64).cpu().numpy()
            probabilities = output["p"].detach().to(torch.float64).cpu().numpy()
            hard = output["b"].detach().cpu().numpy().astype(bool)
            valid = output["valid_e"].detach().cpu().numpy().astype(bool)
            fallback = output.get("fallback", 0)
            if isinstance(fallback, Tensor):
                fallback_rows = fallback.detach().cpu().numpy().astype(bool).reshape(-1)
            else:
                fallback_rows = np.full(len(role_labels[role]), bool(fallback), dtype=bool)

            for index, class_index in enumerate(role_labels[role]):
                edge_valid = valid[index]
                edge_logits = logits[index, edge_valid]
                edge_probabilities = probabilities[index, edge_valid]
                edge_hard = hard[index, edge_valid]
                spread = float(edge_probabilities.std()) if edge_probabilities.size >= 2 else None
                self.units[role][class_index].append(
                    {
                        "id": role_ids[role][index] if index < len(role_ids[role]) else str(index),
                        "num_edges": int(edge_valid.sum()),
                        "spread": spread,
                        "rho_p": (
                            float(edge_probabilities.mean()) if edge_probabilities.size else None
                        ),
                        "rho_det": float(edge_hard.mean()) if edge_hard.size else None,
                        "fallback": bool(
                            fallback_rows[index] if index < fallback_rows.size else False
                        ),
                        "retained_edges": int(edge_hard.sum()),
                        "logits": edge_logits,
                        "probabilities": edge_probabilities,
                    }
                )
        self.prototype_seen = True

    def to_payload(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "stage": self.stage,
            "epoch": self.epoch,
            "partition": self.partition,
            "roles": {},
        }
        for role, classes in self.units.items():
            by_class: dict[str, Any] = {}
            for class_index, units in sorted(classes.items()):
                defined = [float(unit["spread"]) for unit in units if unit["spread"] is not None]
                spreads = np.asarray(defined, dtype=np.float64)
                logits = np.concatenate([unit["logits"] for unit in units])
                probabilities = np.concatenate([unit["probabilities"] for unit in units])
                finite_logits = logits[np.isfinite(logits)]
                finite_probabilities = probabilities[np.isfinite(probabilities)]
                fallback_count = sum(int(unit["fallback"]) for unit in units)
                rho_p = [float(unit["rho_p"]) for unit in units if unit["rho_p"] is not None]
                rho_det = [float(unit["rho_det"]) for unit in units if unit["rho_det"] is not None]
                by_class[str(class_index)] = {
                    "num_units": len(units),
                    "num_defined_spreads": int(spreads.size),
                    "R": float(spreads.mean()) if spreads.size else None,
                    "C": float((spreads >= 0.01).mean()) if spreads.size else None,
                    "Z": float((spreads <= 1e-8).mean()) if spreads.size else None,
                    "all_equal_fraction": float((spreads == 0.0).mean()) if spreads.size else None,
                    "spread_distribution": spreads.tolist(),
                    "mean_expected_retention": float(np.mean(rho_p)) if rho_p else None,
                    "mean_deterministic_retention": float(np.mean(rho_det)) if rho_det else None,
                    "fallback_count": fallback_count,
                    "fallback_rate": fallback_count / len(units) if units else None,
                    "minimum_retained_edges": min(
                        (int(unit["retained_edges"]) for unit in units), default=None
                    ),
                    "edge_logit_finite_count": int(finite_logits.size),
                    "edge_logit_nonfinite_count": int(logits.size - finite_logits.size),
                    "edge_logit_quantiles": _finite_quantiles(logits),
                    "edge_probability_finite_count": int(finite_probabilities.size),
                    "edge_probability_nonfinite_count": int(
                        probabilities.size - finite_probabilities.size
                    ),
                    "edge_probability_quantiles": _finite_quantiles(probabilities),
                    "probability_at_zero_fraction": (
                        float((finite_probabilities == 0.0).mean())
                        if finite_probabilities.size
                        else None
                    ),
                    "probability_at_one_fraction": (
                        float((finite_probabilities == 1.0).mean())
                        if finite_probabilities.size
                        else None
                    ),
                    "probability_intermediacy": (
                        float(
                            ((finite_probabilities > 0.05) & (finite_probabilities < 0.95)).mean()
                        )
                        if finite_probabilities.size
                        else None
                    ),
                    "per_unit": [
                        {
                            key: value
                            for key, value in unit.items()
                            if key not in ("logits", "probabilities")
                        }
                        for unit in units
                    ],
                }
            result["roles"][role] = {
                "status": "available" if by_class else "inactive",
                "by_class": by_class,
            }
        return result


class A0TrainingStability:
    """Read-only counters updated around existing optimizer steps."""

    def __init__(self) -> None:
        self.nonfinite_loss_events: Tensor | None = None
        self.nonfinite_gradient_tensor_events: Tensor | None = None
        self.nonfinite_parameter_tensor_events: Tensor | None = None
        self.gradients: dict[str, dict[str, Any]] = {
            role: {
                "first_trainable_update_norm": None,
                "peak_norm": None,
                "updates_with_gradients": 0,
                "nonfinite_norm_events": None,
            }
            for role in ("instance", "prototype")
        }
        self.fallback: dict[str, dict[str, Tensor]] = {}
        self.device: torch.device | None = None

    @staticmethod
    def _norms(tensors: list[Tensor]) -> Tensor | None:
        if not tensors:
            return None
        return torch.stack(torch._foreach_norm(tensors, 2))

    def _initialize_device_state(self, device: torch.device, num_classes: int) -> None:
        if self.device is not None:
            if self.device != device:
                raise RuntimeError("A0 stability tracker cannot span devices")
            return
        self.device = device
        self.nonfinite_loss_events = torch.zeros((), dtype=torch.long, device=device)
        self.nonfinite_gradient_tensor_events = torch.zeros((), dtype=torch.long, device=device)
        self.nonfinite_parameter_tensor_events = torch.zeros((), dtype=torch.long, device=device)
        for summary in self.gradients.values():
            summary["nonfinite_norm_events"] = torch.zeros((), dtype=torch.long, device=device)
        for role in ("instance", "prototype"):
            self.fallback[role] = {
                "fallback": torch.zeros(num_classes, dtype=torch.long, device=device),
                "units": torch.zeros(num_classes, dtype=torch.long, device=device),
                "minimum_retained_edges": torch.full(
                    (num_classes,), 2**31 - 1, dtype=torch.long, device=device
                ),
            }

    def observe_before_step(
        self,
        *,
        loss: Tensor,
        model: Any,
        mask_outputs: dict[str, Any],
        labels: Tensor,
    ) -> None:
        self._initialize_device_state(loss.device, int(model.num_classes))
        assert self.nonfinite_loss_events is not None
        assert self.nonfinite_gradient_tensor_events is not None
        self.nonfinite_loss_events.add_((~torch.isfinite(loss.detach())).to(torch.long))
        all_gradients = [
            parameter.grad.detach()
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        gradient_norms = self._norms(all_gradients)
        if gradient_norms is not None:
            self.nonfinite_gradient_tensor_events.add_(
                (~torch.isfinite(gradient_norms)).sum().to(torch.long)
            )
        for role, module in (
            ("instance", model.instance_masker),
            ("prototype", model.prototype_masker),
        ):
            gradients = [
                parameter.grad.detach()
                for parameter in module.parameters()
                if parameter.grad is not None
            ]
            norms = self._norms(gradients)
            if norms is not None:
                summary = self.gradients[role]
                summary["updates_with_gradients"] += 1
                norm = norms.square().sum().sqrt()
                if summary["first_trainable_update_norm"] is None:
                    summary["first_trainable_update_norm"] = norm
                finite = torch.isfinite(norm)
                summary["nonfinite_norm_events"].add_((~finite).to(torch.long))
                if summary["peak_norm"] is None:
                    summary["peak_norm"] = torch.where(finite, norm, torch.zeros_like(norm))
                else:
                    summary["peak_norm"] = torch.maximum(
                        summary["peak_norm"],
                        torch.where(finite, norm, torch.zeros_like(norm)),
                    )

            output = mask_outputs.get(role) or {}
            if not output.get("active"):
                continue
            fallback = output.get("fallback_by_graph")
            if isinstance(fallback, Tensor):
                flags = fallback.detach().to(dtype=torch.bool).reshape(-1)
            else:
                fallback_count = output.get("fallback", 0)
                flags = torch.full(
                    (int(output["valid_e"].shape[0]),),
                    bool(fallback_count),
                    dtype=torch.bool,
                    device=loss.device,
                )
            retained = (output["b"] * output["valid_e"]).sum(dim=-1).detach().to(torch.long)
            class_indices = (
                labels.detach().long()
                if role == "instance"
                else torch.tensor(
                    [int(slot.class_index) for slot in model.bank.slots],
                    dtype=torch.long,
                    device=loss.device,
                )
            )
            fallback_state = self.fallback[role]
            fallback_state["units"].index_add_(
                0,
                class_indices,
                torch.ones_like(class_indices, dtype=torch.long),
            )
            fallback_state["fallback"].index_add_(
                0,
                class_indices,
                flags.to(torch.long),
            )
            for class_index in range(int(model.num_classes)):
                selected = retained[class_indices == class_index]
                if selected.numel():
                    fallback_state["minimum_retained_edges"][class_index] = torch.minimum(
                        fallback_state["minimum_retained_edges"][class_index], selected.min()
                    )

    def observe_after_step(self, optimizer: torch.optim.Optimizer) -> None:
        assert self.nonfinite_parameter_tensor_events is not None
        parameters = [
            parameter for group in optimizer.param_groups for parameter in group["params"]
        ]
        norms = self._norms([parameter.detach() for parameter in parameters])
        if norms is not None:
            self.nonfinite_parameter_tensor_events.add_(
                (~torch.isfinite(norms)).sum().to(torch.long)
            )

    def to_payload(self) -> dict[str, Any]:
        fallback: dict[str, Any] = {}
        for role, values in self.fallback.items():
            counts = values["fallback"].detach().cpu().tolist()
            units = values["units"].detach().cpu().tolist()
            minimum = values["minimum_retained_edges"].detach().cpu().tolist()
            fallback[role] = {
                str(class_index): {
                    "fallback": int(count),
                    "units": int(total),
                    "fallback_rate": float(count) / total if total else None,
                    "minimum_retained_edges": (int(minimum[class_index]) if total else None),
                }
                for class_index, (count, total) in enumerate(zip(counts, units, strict=True))
            }
        for summary in self.gradients.values():
            for key in ("first_trainable_update_norm", "peak_norm"):
                value = summary[key]
                summary[key] = None if value is None else float(value.detach().cpu())
            summary["nonfinite_norm_events"] = int(summary["nonfinite_norm_events"].detach().cpu())
        return {
            "nonfinite_loss_events": (
                0 if self.nonfinite_loss_events is None else int(self.nonfinite_loss_events.cpu())
            ),
            "nonfinite_gradient_tensor_events": (
                0
                if self.nonfinite_gradient_tensor_events is None
                else int(self.nonfinite_gradient_tensor_events.cpu())
            ),
            "nonfinite_parameter_tensor_events": (
                0
                if self.nonfinite_parameter_tensor_events is None
                else int(self.nonfinite_parameter_tensor_events.cpu())
            ),
            "masker_gradients": self.gradients,
            "stochastic_training_fallback_by_class": fallback,
        }
