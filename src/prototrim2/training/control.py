"""Capacity control: the shared encoder with an ordinary classification head.

This model is **not ProtoTRIM**.  It exists only to bound what the configured
encoder and readout can express on a task, so that a gap between it and the FF
state can be attributed to the prototype/similarity machinery rather than to
the encoder.

It is deliberately isolated:

* nothing in the ProtoTRIM prediction path imports this module;
* it is reachable only through ``run.kind: encoder_linear_control``;
* its runs are labelled ``encoder_linear_control`` in every artifact.

It shares the dataset, split, optimizer policy, epoch budget and validation
checkpoint rule with the corresponding ProtoTRIM run, so the comparison is a
controlled one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from ..config import ModelConfig, ProtoTRIM2Config
from ..model.encoder import ContextEncoder, build_encoder, target_node_positions
from ..evaluation import per_class_metrics, prediction_metrics
from ..model.features import full_model_example_structural_features, prepare_context_batch
from ..model.similarity import ComparisonView
from ..model.similarity import task_readout
from ..training.stages import select_stage_epoch


class EncoderLinearControl(nn.Module):
    """Shared encoder readout followed by a single linear classifier."""

    def __init__(
        self,
        *,
        input_dim: int,
        num_classes: int,
        edge_dim: int | None,
        config: ModelConfig,
    ) -> None:
        super().__init__()
        self.task = str(config.task)
        self.readout = "target" if self.task == "node_classification" else "sum"
        self.num_classes = int(num_classes)
        self.task = str(config.task)
        encoder_cfg = config.context_encoder
        base_input_dim = int(input_dim) + int(self.task == "node_classification")
        node_encoder = build_encoder(
            input_dim=base_input_dim,
            edge_dim=edge_dim if encoder_cfg.type == "gine" else None,
            encoder_type=encoder_cfg.type,
            hidden_dim=encoder_cfg.hidden_dim,
            num_layers=encoder_cfg.num_layers,
            num_mlp_layers=encoder_cfg.num_mlp_layers,
            trainable_eps=encoder_cfg.trainable_eps,
        )
        self.encoder = ContextEncoder(
            node_encoder, base_input_dim, config.structural_features.enabled
        )
        self.task_input_dim = int(input_dim)
        self.structural_features_enabled = bool(config.structural_features.enabled)
        self.head = nn.Linear(int(encoder_cfg.hidden_dim), self.num_classes)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, batch: Batch) -> Tensor:
        prepared = self._prepare_context(batch)
        encoding = self.encoder(prepared)
        root = None
        if self.task == "node_classification":
            root = target_node_positions(batch) - batch.ptr[:-1]
        view = ComparisonView(
            node_embeddings=encoding.node_embeddings,
            node_validity=encoding.node_validity,
            node_mass=encoding.node_validity.to(encoding.node_embeddings.dtype),
            root_index=root,
        )
        return self.head(task_readout(view, self.task))

    def _prepare_context(self, batch: Batch) -> Batch:
        structural = None
        if self.structural_features_enabled:
            ids = getattr(batch, "graph_id", None)
            if ids is None:
                raise ValueError("structural control input requires graph_id")
            cache = {}
            for graph_id, data in zip(ids, batch.to_data_list(), strict=True):
                cache[str(graph_id)] = full_model_example_structural_features(
                    data.edge_index, int(data.num_nodes)
                )
            structural = cache
        return prepare_context_batch(batch, task=self.task, structural_by_id=structural)

    def batchify(self, data_list: list[Data]) -> Batch:
        return Batch.from_data_list(data_list)

    @torch.no_grad()
    def evaluate(self, data_list: list[Data], num_classes: int) -> dict[str, Any]:
        self.eval()
        batch = self.batchify(data_list).to(self.device)
        logits = self(batch)
        probabilities = torch.softmax(logits, dim=-1)
        labels = batch.y.long()
        return {
            **prediction_metrics(probabilities, labels, num_classes),
            **per_class_metrics(probabilities, labels, num_classes),
        }


def train_control(
    control: EncoderLinearControl,
    config: ProtoTRIM2Config,
    train_data: list[Data],
    validation_data: list[Data],
    num_classes: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    """Train the control with the same optimizer/epoch/checkpoint policy.

    Returns ``(history, best_state, best_epoch)``. Selection maximizes
    validation balanced accuracy, minimizes validation CE on exact ties, then
    chooses the earliest epoch. The test split is never consulted.
    """
    device = torch.device(
        "cuda"
        if config.training.device == "auto" and torch.cuda.is_available()
        else ("cpu" if config.training.device == "auto" else config.training.device)
    )
    control.to(device)
    optimizer = torch.optim.Adam(
        control.parameters(),
        lr=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
    )
    scheduler_cfg = config.training.scheduler
    base_lr = float(config.optimizer.learning_rate)
    rng = np.random.default_rng(int(config.training.seed))

    history: list[dict[str, Any]] = []
    states: dict[int, dict[str, Any]] = {}
    for epoch in range(1, int(config.training.epochs) + 1):
        for group in optimizer.param_groups:
            group["lr"] = base_lr * (scheduler_cfg.gamma ** (epoch // scheduler_cfg.step_size))
        control.train()
        total, processed = 0.0, 0
        for _ in range(int(config.training.iterations_per_epoch)):
            indices = rng.permutation(len(train_data))[: config.training.batch_size]
            batch = control.batchify([train_data[int(i)] for i in indices]).to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(control(batch), batch.y.long())
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * int(batch.num_graphs)
            processed += int(batch.num_graphs)

        metrics = control.evaluate(validation_data, num_classes)
        row = {
            "stage": "control",
            "epoch": epoch,
            "train_loss": total / max(processed, 1),
            **{f"validation_{key}": value for key, value in metrics.items()},
        }
        history.append(row)
        states[epoch] = {
            key: value.detach().cpu().clone() for key, value in control.state_dict().items()
        }

    best_epoch = select_stage_epoch(
        history,
        {
            "predictive_metric": "validation_balanced_accuracy",
            "selection_metric": "validation_ce",
            "predictive_mode": "max",
            "selection_mode": "min",
            "predictive_tolerance": 0.0,
        },
    )
    control.load_state_dict(states[best_epoch])
    return history, states[best_epoch], best_epoch
