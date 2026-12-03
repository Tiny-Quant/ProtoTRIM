"""Canonical six_step_v1 ProtoTRIM2 model implementation."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch_geometric.data import Batch, Data

from .config import ModelConfig
from .encoder import (
    ContextEncoder,
    NodeEncoding,
    build_encoder,
    target_node_positions,
)
from .feature_selection import ConditionalFeatureSelector, FeatureSelectionOutput
from .masking import (
    EdgeMasker,
    EdgeTopology,
    EdgeTopologyCache,
    arc_gates_from_undirected,
    build_batch_topology,
    build_rationale_batch,
    edge_representations,
    empty_graph_fallback,
    endpoint_membership,
    gumbel_sigmoid_sample,
    mass_matched_topk_mask,
    rationale_geodesic_cost,
    role_node_mass,
    target_anchor_diagnostics,
)
from .node_features import (
    full_model_example_structural_features,
    prepare_context_batch,
    prepare_rationale_features,
)
from .prediction import PredictionOutput, build_aggregator
from .selection import GraphCandidate, PrototypeBank, PrototypeSelector
from .selection_geometry import (
    DistanceMatrixResult,
    build_parent_distance_matrix,
    candidate_data_hash,
    tensor_state_hash,
)
from .similarity import ComparisonView, build_similarity
from .stages import StageSpec


@contextmanager
def _preserve_module_modes(module: nn.Module) -> Generator[None, None, None]:
    states = [(child, child.training) for child in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for child, training in states:
            child.train(training)


class ProtoTRIM2(nn.Module):
    """Two-encoder prototype model with edge-local structural MASK."""

    def __init__(
        self,
        *,
        input_dim: int,
        num_classes: int,
        edge_dim: int | None,
        config: ModelConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.task = str(config.task)
        self.is_node_task = self.task == "node_classification"
        self.num_classes = int(num_classes)
        self.k_per_class = int(config.prototypes.k_per_class)
        self.self_match = str(config.prototypes.self_match)
        self.raw_input_dim = int(input_dim)
        self.input_dim = self.raw_input_dim
        self.base_input_dim = self.raw_input_dim + int(self.is_node_task)
        context_cfg = config.context_encoder
        rationale_cfg = config.rationale_encoder
        if (
            context_cfg.type != rationale_cfg.type
            or context_cfg.edge_dim != rationale_cfg.edge_dim
        ):
            raise ValueError("E_F and E_R must use compatible encoder and edge dimensions")
        encoder_edge_dim = edge_dim if context_cfg.type == "gine" else None
        context_gnn = build_encoder(
            input_dim=self.base_input_dim,
            edge_dim=encoder_edge_dim,
            encoder_type=context_cfg.type,
            hidden_dim=context_cfg.hidden_dim,
            num_layers=context_cfg.num_layers,
            num_mlp_layers=context_cfg.num_mlp_layers,
            trainable_eps=context_cfg.trainable_eps,
            rationale_norm=False,
        )
        self.context_encoder = ContextEncoder(
            context_gnn,
            self.base_input_dim,
            structural_features=config.structural_features.enabled,
        )
        self.rationale_encoder = build_encoder(
            input_dim=self.base_input_dim,
            edge_dim=edge_dim if rationale_cfg.type == "gine" else None,
            encoder_type=rationale_cfg.type,
            hidden_dim=rationale_cfg.hidden_dim,
            num_layers=rationale_cfg.num_layers,
            num_mlp_layers=rationale_cfg.num_mlp_layers,
            trainable_eps=rationale_cfg.trainable_eps,
            rationale_norm=True,
        )
        self.encoder_output_dim = int(self.context_encoder.node_embedding_dim)
        self.predictor = build_aggregator(
            config.aggregation.type, self.num_classes, self.k_per_class
        )

        structural_cfg = config.masking.structural
        self.instance_masker = EdgeMasker(
            node_dim=self.encoder_output_dim,
            hidden_dim=structural_cfg.hidden_dim,
            init_retention=structural_cfg.init_retention,
        )
        self.prototype_masker = EdgeMasker(
            node_dim=self.encoder_output_dim,
            hidden_dim=structural_cfg.hidden_dim,
            init_retention=structural_cfg.init_retention,
        )
        self.tau = float(structural_cfg.tau)

        feature_cfg = config.feature_selection
        self.feature_selection_enabled = bool(feature_cfg.enabled)
        if self.feature_selection_enabled:
            if not self.is_node_task:
                raise ValueError("feature selection requires rooted node-task examples")
            self.feature_selector: ConditionalFeatureSelector | None = ConditionalFeatureSelector(
                input_dim=self.encoder_output_dim,
                num_features=self.raw_input_dim,
                init_retention=feature_cfg.initialization_retention,
                beta=feature_cfg.beta,
                gamma=feature_cfg.gamma,
                zeta=feature_cfg.zeta,
            )
        else:
            self.feature_selector = None

        self.similarity = build_similarity(config.similarity, task=self.task)
        self.similarity_type = str(config.similarity.type)
        self._needs_structure = self.similarity_type == "fgw"
        self._structure_max_hops = (
            int(config.similarity.fgw.structure_cost.max_hops) if self._needs_structure else 0
        )
        selection_cfg = config.prototypes.selection
        self.selector = PrototypeSelector(
            num_classes=self.num_classes,
            k_per_class=self.k_per_class,
            strategy=selection_cfg.strategy,
            seed=selection_cfg.seed,
            refresh_at=selection_cfg.refresh_at,
            refresh_after_best=selection_cfg.refresh_after_best,
        )

        self.bank: PrototypeBank | None = None
        self._prototype_candidates: list[GraphCandidate] = []
        self._prototype_training_ids: set[str] | None = None
        self._context_data_by_id: dict[str, Data] = {}
        self._dataset_identity = "unknown"
        self._split_identity = "unknown"
        self._structural_by_id: dict[str, Tensor] = {}
        self._frozen_context_cache: dict[str, tuple[Tensor, int]] = {}
        self._frozen_context_cache_enabled = False
        self._candidate_view_cache: dict[str, ComparisonView] = {}
        self._candidate_view_state_hash: str | None = None
        self._candidate_encoding_metadata: dict[str, Any] = {}
        self.selection_cache_dir: Path | None = None
        self._selection_geometry_metadata: dict[str, Any] = {}
        self._self_match_parent_ordinals: Tensor | None = None
        self._prototype_batch_cache: dict[str, Batch] = {}
        self._topology_cache = EdgeTopologyCache()
        self._active_stage: StageSpec | None = None
        self.register_buffer("rationale_initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("rationale_init_source_hash", torch.zeros(32, dtype=torch.uint8))
        self.architecture_events: list[dict[str, Any]] = []

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def effective_selection_geometry(self) -> str:
        return self.similarity_type

    def set_selection_cache_dir(self, path: str | Path | None) -> None:
        self.selection_cache_dir = None if path is None else Path(path)

    """
    STEP 1: PROTOTYPE PARENT SELECTION

    For each class c, select K distinct training graphs:
        P_c = {P_c1, ..., P_cK},  P_ck in D_c.

    Initialization: seeded random sampling without replacement.

    Optional refresh: classwise K-medoids using full-context
    embeddings, minimizing
        sum_{G_i in D_c} min_{P in P_c} d(E_F(G_i), E_F(P)).

    Parent identities are discrete and non-differentiable.
    They remain fixed between explicitly scheduled refresh events.
    """
    def initialize_prototypes(
        self,
        candidates: list[GraphCandidate],
        training_ids: set[str] | None = None,
        *,
        dataset_identity: str | None = None,
        split_identity: str | None = None,
    ) -> None:
        if self.is_node_task:
            missing = [
                item.graph_id
                for item in candidates
                if getattr(item.data, "target_node_index", None) is None
            ]
            if missing:
                raise ValueError(f"node-task candidates require target_node_index: {missing[:3]}")
        self._prototype_candidates = list(candidates)
        self._prototype_training_ids = training_ids
        self._dataset_identity = str(dataset_identity or "unknown")
        self._split_identity = str(split_identity or "unknown")
        self._context_data_by_id = {item.graph_id: item.data for item in candidates}
        self._structural_by_id.clear()
        if self.config.structural_features.enabled:
            for item in candidates:
                self._structural_by_id[item.graph_id] = full_model_example_structural_features(
                    item.data.edge_index, int(item.data.num_nodes)
                )
        self._frozen_context_cache.clear()
        self._frozen_context_cache_enabled = False
        self._candidate_view_cache.clear()
        self._candidate_view_state_hash = None
        self.bank = self.selector.initialize(candidates, training_ids=training_ids)
        self._prepare_self_match()
        self._prototype_batch_cache.clear()
        self._precompute_topologies()

    def _prepare_self_match(self) -> None:
        self._self_match_parent_ordinals = None
        if self.self_match != "excluded_at_train" or self.bank is None:
            return
        ordered = sorted(self._prototype_candidates, key=lambda item: item.graph_id)
        for ordinal, item in enumerate(ordered):
            item.data.candidate_ordinal = torch.tensor([ordinal], dtype=torch.long)
        ordinal_of = {item.graph_id: index for index, item in enumerate(ordered)}
        self._self_match_parent_ordinals = torch.tensor(
            [ordinal_of[parent_id] for parent_id in self.bank.parent_ids], dtype=torch.long
        )

    def self_match_exclusion(self, batch: Batch) -> Tensor | None:
        ordinals = getattr(batch, "candidate_ordinal", None)
        if (
            not self.training
            or self.self_match != "excluded_at_train"
            or ordinals is None
            or self._self_match_parent_ordinals is None
        ):
            return None
        flat = ordinals.reshape(-1).long()
        exclude = flat[:, None] == self._self_match_parent_ordinals.to(flat.device)[None, :]
        return exclude.view(flat.numel(), self.num_classes, self.k_per_class)

    def ensure_rationale_initialized(self, stage_id: str) -> dict[str, Any] | None:
        """Copy compatible E_F trunk state once, without copying ``phi_S``."""
        if bool(self.rationale_initialized):
            return None
        source = self.context_encoder.encoder.state_dict()
        target = self.rationale_encoder.state_dict()
        if set(source) != set(target):
            raise RuntimeError("E_F/E_R trunk state keys are incompatible for initialization")
        for name, value in source.items():
            if target[name].shape != value.shape:
                raise RuntimeError(f"E_F/E_R state shape mismatch at {name}")
        self.rationale_encoder.load_state_dict(source, strict=True)
        digest = bytes.fromhex(tensor_state_hash(self.context_encoder))
        self.rationale_init_source_hash.copy_(
            torch.tensor(list(digest), dtype=torch.uint8, device=self.device)
        )
        self.rationale_initialized.fill_(True)
        event = {
            "event": "rationale_encoder_initialized_from_context",
            "stage": str(stage_id),
            "source_encoder_state_sha256": digest.hex(),
            "copied_state_keys": sorted(source),
            "skipped_context_only_modules": (
                ["context_encoder.structural_projection"]
                if self.context_encoder.structural_projection is not None
                else []
            ),
        }
        self.architecture_events.append(event)
        return event

    def configure_stage(self, stage: StageSpec) -> None:
        self._active_stage = stage
        if stage.instance_mask == "learned" or stage.prototype_mask == "learned":
            self.ensure_rationale_initialized(stage.stage_id)

    def stage_parameters(self, group: str) -> list[nn.Parameter]:
        modules: dict[str, nn.Module | None] = {
            "context_encoder": self.context_encoder,
            "rationale_encoder": self.rationale_encoder,
            "instance_masker": self.instance_masker,
            "prototype_masker": self.prototype_masker,
            "feature_selector": self.feature_selector,
            "predictor": self.predictor,
        }
        if group not in modules:
            raise ValueError(f"unknown parameter group: {group!r}")
        module = modules[group]
        return [] if module is None else list(module.parameters())

    def _prototype_batch(self) -> Batch:
        if self.bank is None:
            raise RuntimeError("initialize_prototypes must be called before forward")
        key = str(self.device)
        if key not in self._prototype_batch_cache:
            graphs = list(self.bank.parents)
            for slot, data in zip(self.bank.slots, graphs, strict=True):
                data.graph_id = slot.parent_id
            self._prototype_batch_cache[key] = Batch.from_data_list(graphs).to(self.device)
        return self._prototype_batch_cache[key]

    @staticmethod
    def _join_batches(left: Batch, right: Batch) -> Batch:
        node_offset = int(left.x.size(0))
        joined = Batch()
        joined.x = torch.cat((left.x, right.x), dim=0)
        joined.edge_index = torch.cat((left.edge_index, right.edge_index + node_offset), dim=1)
        joined.batch = torch.cat((left.batch, right.batch + int(left.num_graphs)), dim=0)
        joined.ptr = torch.cat((left.ptr, right.ptr[1:] + node_offset), dim=0)
        if hasattr(left, "y") and hasattr(right, "y"):
            joined.y = torch.cat((left.y.reshape(-1), right.y.reshape(-1)))
        for field in ("edge_attr", "structural_features"):
            left_value = getattr(left, field, None)
            right_value = getattr(right, field, None)
            if left_value is not None or right_value is not None:
                if left_value is None or right_value is None:
                    raise ValueError(f"both roles must have {field} or neither may have it")
                setattr(joined, field, torch.cat((left_value, right_value), dim=0))
        left_target = getattr(left, "target_node_index", None)
        right_target = getattr(right, "target_node_index", None)
        if left_target is not None or right_target is not None:
            if left_target is None or right_target is None:
                raise ValueError("both roles must carry target_node_index or neither may carry it")
            joined.target_node_index = torch.cat(
                (left_target.reshape(-1), right_target.reshape(-1) + node_offset)
            )
        # Candidate ordinals belong only to the instance batch and are used by
        # the aggregator for self-match exclusion, never by E_F.
        candidate_ordinal = getattr(left, "candidate_ordinal", None)
        if candidate_ordinal is not None:
            joined.candidate_ordinal = candidate_ordinal
        left_ids = getattr(left, "graph_id", None)
        right_ids = getattr(right, "graph_id", None)
        if left_ids is not None and right_ids is not None:
            joined.graph_id = list(left_ids) + list(right_ids)
        return joined

    def _ensure_structural_features(self, batch: Batch) -> None:
        if not self.config.structural_features.enabled:
            return
        ids = getattr(batch, "graph_id", None)
        if ids is None or len(ids) != int(batch.num_graphs):
            raise ValueError("E_F structural input requires graph_id for every model example")
        for graph_id, data in zip(ids, batch.to_data_list(), strict=True):
            key = str(graph_id)
            if key not in self._structural_by_id:
                self._structural_by_id[key] = full_model_example_structural_features(
                    data.edge_index, int(data.num_nodes)
                )

    def _prepare_context(self, batch: Batch) -> Batch:
        if getattr(batch, "graph_id", None) is not None:
            for graph_id, data in zip(batch.graph_id, batch.to_data_list(), strict=True):
                self._context_data_by_id.setdefault(str(graph_id), data)
        self._ensure_structural_features(batch)
        structural = None
        if self.config.structural_features.enabled:
            structural = self._structural_by_id
        return prepare_context_batch(batch, task=self.task, structural_by_id=structural)

    @staticmethod
    def _split_encoding(
        encoding: NodeEncoding, first_count: int
    ) -> tuple[NodeEncoding, NodeEncoding]:
        return (
            NodeEncoding(
                encoding.node_embeddings[:first_count], encoding.node_validity[:first_count]
            ),
            NodeEncoding(
                encoding.node_embeddings[first_count:], encoding.node_validity[first_count:]
            ),
        )

    def _context_cache_get(self, batches: Sequence[Batch]) -> list[NodeEncoding]:
        """Cache one full E_F node tensor per graph only while E_F is frozen."""
        ids: list[str] = []
        data_by_id: dict[str, Data] = {}
        for batch in batches:
            if getattr(batch, "graph_id", None) is None:
                raise ValueError("frozen E_F caching requires graph_id on every example")
            for graph_id, data in zip(batch.graph_id, batch.to_data_list(), strict=True):
                key = str(graph_id)
                ids.append(key)
                data_by_id.setdefault(key, data)
        missing = list(dict.fromkeys(key for key in ids if key not in self._frozen_context_cache))
        if missing:
            graphs = []
            for key in missing:
                data = data_by_id[key].clone()
                data.graph_id = key
                graphs.append(data)
            raw = Batch.from_data_list(graphs).to(self.device)
            context = self._prepare_context(raw)
            with _preserve_module_modes(self.context_encoder), torch.no_grad():
                encoded = self.context_encoder(context)
            for index, key in enumerate(missing):
                count = int(raw.ptr[index + 1] - raw.ptr[index])
                self._frozen_context_cache[key] = (
                    encoded.node_embeddings[index, :count].detach().cpu().clone(),
                    count,
                )
        result = []
        for batch in batches:
            rows = [
                self._frozen_context_cache[str(key)][0].to(self.device) for key in batch.graph_id
            ]
            lengths = [int(row.size(0)) for row in rows]
            dense = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
            validity = (
                torch.arange(dense.size(1), device=self.device)[None, :]
                < torch.tensor(lengths, device=self.device)[:, None]
            )
            result.append(NodeEncoding(dense, validity))
        return result

    def set_frozen_context_cache(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled and any(
            parameter.requires_grad for parameter in self.context_encoder.parameters()
        ):
            raise ValueError("frozen context cache requires a fully frozen E_F")
        if enabled and any(
            module.training
            for module in self.context_encoder.modules()
            if isinstance(module, nn.BatchNorm1d)
        ):
            raise ValueError("frozen context cache requires frozen E_F normalization statistics")
        self._frozen_context_cache_enabled = enabled
        self._frozen_context_cache.clear()

    """
    Step 2: Full-context encoding.

    Encode input graphs and selected prototype parents using
    the shared full-context GNN E_F.

        H_i^F  = E_F(G_i)
        H_ck^F = E_F(P_ck)

    For node classification, append a target-node indicator
    to each node's input features. Optional structural features
    are projected and added before message passing.

    Both roles share the same encoder parameters. Their batches
    are joined for encoding and subsequently separated.

    No rationale masking is applied at this stage.

    Returns:
        context_i: Instance node embeddings and validity masks.
        context_p: Prototype node embeddings and validity masks.
        topo_i: Instance undirected-edge topology.
        topo_p: Prototype undirected-edge topology.
    """
    def _context_pass(
        self, instance_batch: Batch, prototype_batch: Batch
    ) -> tuple[NodeEncoding, NodeEncoding, EdgeTopology, EdgeTopology]:
        if self._frozen_context_cache_enabled:
            context_i, context_p = self._context_cache_get((instance_batch, prototype_batch))
        else:
            prepared_i = self._prepare_context(instance_batch)
            prepared_p = self._prepare_context(prototype_batch)
            joined = self._join_batches(prepared_i, prepared_p)
            encoded = self.context_encoder(joined)
            context_i, context_p = self._split_encoding(encoded, int(instance_batch.num_graphs))
        ids_i = [str(key) for key in instance_batch.graph_id]
        ids_p = [str(key) for key in prototype_batch.graph_id]
        topo_i = build_batch_topology(self._topology_cache, ids_i, instance_batch)
        topo_p = build_batch_topology(self._topology_cache, ids_p, prototype_batch)
        return context_i, context_p, topo_i, topo_p

    def _precompute_topologies(self) -> None:
        for item in self._prototype_candidates:
            self._topology_cache.precompute(item.graph_id, item.data.edge_index)
        if self.bank is not None:
            for slot in self.bank.slots:
                self._topology_cache.precompute(slot.parent_id, slot.parent.edge_index)

    def encode_candidates(self, candidates: Sequence[GraphCandidate]) -> dict[str, ComparisonView]:
        """Encode full/context candidates for geometry-matched parent selection."""
        return self._encode_full_candidates(candidates)

    def _selection_distances(self, candidates: Sequence[GraphCandidate]) -> DistanceMatrixResult:
        views = self.encode_candidates(candidates)
        context = {
            "dataset_identity": self._dataset_identity,
            "split_identity": self._split_identity,
            "context_encoder_state_hash": tensor_state_hash(self.context_encoder),
            "geometry_parameters": self.config.similarity,
            "structural_features": self.config.structural_features,
        }
        return build_parent_distance_matrix(
            candidates,
            views,
            similarity=self.similarity,
            task=self.task,
            cache_dir=None
            if self.selection_cache_dir is None
            else self.selection_cache_dir / "pairwise_distances",
            cache_context=context,
            symmetry_atol=self.config.prototypes.selection.symmetry_atol,
        )

    def maybe_refresh_prototypes(self, stage_id: str, epoch: int) -> bool:
        if self.bank is None or not self.selector.should_refresh(stage_id, epoch):
            return False
        distance_result = self._selection_distances(self._prototype_candidates)
        new_bank = self.selector.refresh(
            stage_id=stage_id,
            epoch=epoch,
            bank=self.bank,
            candidates=self._prototype_candidates,
            distances=distance_result.distances,
            training_ids=self._prototype_training_ids,
        )
        self._install_refreshed_bank(new_bank, distance_result)
        return True

    def refresh_prototypes_after_best_stage(self, stage_id: str, epoch: int) -> bool:
        """Refresh using E_F after restoring a declared stage's best snapshot."""
        if self.bank is None or not self.selector.should_refresh_after_best(stage_id):
            return False
        distance_result = self._selection_distances(self._prototype_candidates)
        new_bank = self.selector.refresh_after_best(
            stage_id=stage_id,
            epoch=epoch,
            bank=self.bank,
            candidates=self._prototype_candidates,
            distances=distance_result.distances,
            training_ids=self._prototype_training_ids,
        )
        self._install_refreshed_bank(new_bank, distance_result)
        return True

    def _install_refreshed_bank(self, new_bank: PrototypeBank, distance_result: Any) -> None:
        updated_history = []
        for event in new_bank.history:
            event = dict(event)
            if event.get("event_type") == "refresh_kmedoids":
                label = int(event["class"])
                details = distance_result.class_metadata[label]
                event["geometry"] = self.similarity.geometry
                event["distance_matrix_sha256"] = details.get("matrix_sha256")
                event["distance_cache_key"] = details.get("cache_key")
                event["distance_cache_hit"] = bool(details.get("cache_hit", False))
            updated_history.append(event)
        self.bank = PrototypeBank(
            new_bank.slots,
            new_bank.num_classes,
            new_bank.k_per_class,
            new_bank.algorithm,
            tuple(updated_history),
        )
        self._selection_geometry_metadata = {
            **distance_result.cache_metadata,
            "candidate_encoding": dict(self._candidate_encoding_metadata),
            "class_geometry": distance_result.class_metadata,
            "kmedoids": {
                int(label): {
                    key: values
                    for key, values in detail.items()
                    if key
                    in (
                        "algorithm",
                        "objective",
                        "iteration_count",
                        "swap_count",
                        "build_seconds",
                        "swap_seconds",
                        "termination_reason",
                        "initial_medoids",
                        "final_medoids",
                        "assignments",
                        "candidate_set_sha256",
                        "matrix_sha256",
                        "tie_break_rule",
                    )
                }
                for label, detail in distance_result.class_metadata.items()
            },
        }
        self._prepare_self_match()
        self._prototype_batch_cache.clear()
        self._frozen_context_cache.clear()
        self._precompute_topologies()

    def _self_match_mask(self, batch: Batch) -> Tensor | None:
        ordinals = getattr(batch, "candidate_ordinal", None)
        if (
            not self.training
            or self.self_match != "excluded_at_train"
            or ordinals is None
            or self._self_match_parent_ordinals is None
        ):
            return None
        flat = ordinals.reshape(-1).long()
        mask = flat[:, None] == self._self_match_parent_ordinals.to(flat.device)[None]
        return mask.view(flat.numel(), self.num_classes, self.k_per_class)

    def _local_root_indices(self, batch: Batch) -> Tensor | None:
        if not self.is_node_task:
            return None
        return target_node_positions(batch) - batch.ptr[:-1]

    def _mask_role(
        self,
        role: str,
        context: NodeEncoding,
        topology: EdgeTopology,
        *,
        training: bool,
        generator: torch.Generator | None,
        mask_override: Tensor | None,
    ) -> dict[str, Any]:
        masker = self.instance_masker if role == "instance" else self.prototype_masker
        edge_values, valid = edge_representations(context.node_embeddings, topology)
        logits = masker(edge_values).masked_fill(~valid, float("-inf"))
        probability = torch.sigmoid(logits)
        fallback: Tensor | int = 0
        if training:
            y, hard, hard_st = gumbel_sigmoid_sample(logits, self.tau, generator)
        else:
            y = probability
            minimum = 0 if self.is_node_task else 1
            hard = mass_matched_topk_mask(probability, valid, min_edges=minimum)
            hard_st = hard
        fallback_by_graph = (hard.sum(dim=-1) == 0) & valid.any(dim=-1)
        if not self.is_node_task:
            hard, fallback = empty_graph_fallback(hard, logits, valid)
            hard_st = hard + y - y.detach() if training else hard
        else:
            fallback_by_graph = torch.zeros_like(fallback_by_graph)
        if mask_override is not None:
            if training:
                raise RuntimeError("mask_override is evaluation-only")
            if mask_override.shape != hard.shape:
                raise ValueError(f"mask_override[{role}] has wrong shape")
            hard = (mask_override.to(hard.device) > 0.5) & valid
            hard_st = hard
        return {
            "active": True,
            "logits": logits,
            "p": probability,
            "y": y,
            "b": hard,
            "b_st": hard_st,
            "valid_e": valid,
            "topo": topology,
            "fallback": fallback,
            "fallback_by_graph": fallback_by_graph,
            "rho_p": (probability * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1),
        }

    def _membership(
        self,
        output: dict[str, Any],
        batch: Batch,
    ) -> Tensor:
        n_max = int((batch.ptr[1:] - batch.ptr[:-1]).max())
        hard, soft = endpoint_membership(output["b"], output["y"], output["topo"], n_max)
        if self.is_node_task:
            roots = self._local_root_indices(batch)
            rows = torch.arange(int(batch.num_graphs), device=batch.x.device)
            hard = hard.clone()
            soft = soft.clone()
            hard[rows, roots] = 1.0
            soft[rows, roots] = 1.0
        return hard + soft - soft.detach()

    def _feature_output(
        self,
        role: str,
        context: NodeEncoding,
        batch: Batch,
        *,
        active: bool,
    ) -> FeatureSelectionOutput | None:
        if not self.feature_selection_enabled or not active:
            return None
        if self.feature_selector is None:
            raise RuntimeError("feature-selection config enabled without M_X")
        roots = self._local_root_indices(batch)
        row = torch.arange(int(batch.num_graphs), device=batch.x.device)
        target = context.node_embeddings[row, roots]
        return self.feature_selector(target)

    def _node_input(
        self,
        batch: Batch,
        feature_output: FeatureSelectionOutput | None,
        *,
        training: bool,
    ) -> Tensor:
        gates = None
        if feature_output is not None:
            gates = (
                feature_output.hard_st_gates
                if training
                else feature_output.hard_deterministic_gates.to(batch.x.dtype)
            )
        return prepare_rationale_features(batch, task=self.task, feature_gates=gates)

    def _literal_batch(self, batch: Batch, output: dict[str, Any]) -> Batch:
        if not output.get("active"):
            return batch
        topology = output["topo"]
        keep_arcs = output["b"][topology.arc_graph, topology.arc_uid].bool()
        anchors = target_node_positions(batch) if self.is_node_task else None
        return build_rationale_batch(batch, keep_arcs, anchors)

    def _encode_rationale_role(
        self,
        role: str,
        batch: Batch,
        context: NodeEncoding,
        mask_output: dict[str, Any] | None,
        *,
        training: bool,
        generator: torch.Generator | None,
    ) -> tuple[NodeEncoding, Batch, Tensor | None]:
        if mask_output is None:
            raise ValueError("mask output is required for rationale encoding")
        feature_output = mask_output.get("feature")
        if training:
            rationale_batch = batch.clone()
            membership = mask_output.get("membership")
            edge_gate = arc_gates_from_undirected(mask_output["b_st"], mask_output["topo"])
        else:
            rationale_batch = self._literal_batch(batch, mask_output)
            membership = torch.ones(
                (
                    int(rationale_batch.num_graphs),
                    int((rationale_batch.ptr[1:] - rationale_batch.ptr[:-1]).max()),
                ),
                dtype=rationale_batch.x.dtype,
                device=rationale_batch.x.device,
            )
            counts = rationale_batch.ptr[1:] - rationale_batch.ptr[:-1]
            membership = (
                torch.arange(membership.size(1), device=batch.x.device)[None] < counts[:, None]
            )
            membership = membership.to(batch.x.dtype)
            edge_gate = None
        rationale_batch.x = self._node_input(rationale_batch, feature_output, training=training)
        encoded = self.rationale_encoder(
            rationale_batch,
            edge_gate=edge_gate,
            node_participation=None if membership is None else membership.flatten(),
        )
        return encoded, rationale_batch, membership

    def _view(
        self,
        encoding: NodeEncoding,
        batch: Batch,
        *,
        membership: Tensor | None,
        structure: Tensor | None = None,
    ) -> ComparisonView:
        validity = encoding.node_validity
        root = self._local_root_indices(batch)
        mass = role_node_mass(validity, membership=membership, anchors_local=root)
        return ComparisonView(
            node_embeddings=encoding.node_embeddings,
            node_validity=validity,
            node_mass=mass,
            root_index=root,
            structure=structure,
        )

    def _full_structure(self, batch: Batch, topology: EdgeTopology) -> Tensor:
        maximum_nodes = int((batch.ptr[1:] - batch.ptr[:-1]).max())
        keep = torch.zeros(
            (int(batch.num_graphs), max(int(topology.num_undirected_max), 1)),
            device=batch.x.device,
        )
        if topology.uid_local.numel():
            keep[topology.uid_graph, topology.uid_local] = 1.0
        return rationale_geodesic_cost(
            keep, topology, maximum_nodes, max_hops=self._structure_max_hops
        )

    def _rationale_structure(self, output: dict[str, Any], node_count: int) -> Tensor:
        return rationale_geodesic_cost(
            output["b"],
            output["topo"],
            node_count,
            max_hops=self._structure_max_hops,
        )

    def _encode_full_candidates(
        self, candidates: Sequence[GraphCandidate]
    ) -> dict[str, ComparisonView]:
        """Build full E_F geometry views, reusing content-addressed encodings."""
        if not candidates:
            return {}
        cache_lookup_started = time.perf_counter()
        state_hash = tensor_state_hash(self.context_encoder)
        ordered = sorted(candidates, key=lambda item: item.graph_id)
        ids = [item.graph_id for item in ordered]
        cache_key_payload = {
            "schema": "six_step_v1_candidate_encodings_v1",
            "dataset": self._dataset_identity,
            "split": self._split_identity,
            "candidate_ids": ids,
            "candidate_data_sha256": {
                item.graph_id: candidate_data_hash(item) for item in ordered
            },
            "context_state_hash": state_hash,
            "task": self.task,
            "structural_features": self.config.structural_features,
        }
        key = hashlib.sha256(
            json.dumps(cache_key_payload, sort_keys=True, default=str).encode()
        ).hexdigest()
        if self._candidate_view_state_hash == key and set(ids).issubset(
            self._candidate_view_cache
        ):
            self._candidate_encoding_metadata = {
                "cache_hit": True,
                "cache_source": "memory",
                "lookup_seconds": time.perf_counter() - cache_lookup_started,
                "candidate_count": len(ids),
                "node_count": sum(int(item.data.num_nodes) for item in ordered),
            }
            return {graph_id: self._candidate_view_cache[graph_id] for graph_id in ids}
        candidate_nodes: dict[str, Tensor] = {}
        candidate_masses: dict[str, Tensor] = {}
        candidate_structures: dict[str, Tensor] = {}
        candidate_roots: dict[str, int] = {}
        disk_cache_hit = False
        artifact = (
            None
            if self.selection_cache_dir is None
            else self.selection_cache_dir / "candidate_encodings" / f"{key}.npz"
        )
        if artifact is not None and artifact.exists():
            try:
                with np.load(artifact, allow_pickle=False) as saved:
                    metadata = json.loads(bytes(saved["metadata"].tolist()).decode())
                    nodes = np.asarray(saved["nodes"], dtype=np.float32)
                    offsets = saved["offsets"].astype(np.int64)
                    roots = np.asarray(saved["root_indices"], dtype=np.int64)
                    masses = np.asarray(saved["masses"], dtype=np.float32)
                    structure_offsets = np.asarray(saved["structure_offsets"], dtype=np.int64)
                    structures = np.asarray(saved["structures"], dtype=np.float32)
                    digest = hashlib.sha256()
                    for array in (nodes, offsets, roots, masses, structure_offsets, structures):
                        digest.update(np.ascontiguousarray(array).tobytes())
                    if (
                        metadata.get("cache_key") == key
                        and metadata.get("arrays_sha256") == digest.hexdigest()
                    ):
                        disk_cache_hit = True
                        candidate_nodes = {
                            item.graph_id: torch.from_numpy(
                                nodes[offsets[i] : offsets[i + 1]].copy()
                            ).to(self.device)
                            for i, item in enumerate(ordered)
                        }
                        candidate_masses = {
                            item.graph_id: torch.from_numpy(
                                masses[offsets[i] : offsets[i + 1]].copy()
                            )
                            .to(self.device)
                            .unsqueeze(0)
                            for i, item in enumerate(ordered)
                        }
                        candidate_roots = {
                            item.graph_id: int(roots[i]) for i, item in enumerate(ordered)
                        }
                        if self._needs_structure:
                            candidate_structures = {
                                item.graph_id: torch.from_numpy(
                                    structures[
                                        structure_offsets[i] : structure_offsets[i + 1]
                                    ].copy()
                                )
                                .reshape(1, int(offsets[i + 1] - offsets[i]), -1)
                                .to(self.device)
                                for i, item in enumerate(ordered)
                            }
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                candidate_nodes = {}
        if len(candidate_nodes) != len(ordered):
            candidate_nodes.clear()
            candidate_masses.clear()
            cpu_nodes: dict[str, np.ndarray] = {}
            cpu_structures: dict[str, np.ndarray] = {}
            candidate_roots = {}
            encoding_started = time.perf_counter()
            for start in range(0, len(ordered), 64):
                subset = ordered[start : start + 64]
                rows = []
                for item in subset:
                    data = item.data.clone()
                    data.graph_id = item.graph_id
                    rows.append(data)
                raw = Batch.from_data_list(rows).to(self.device)
                context = self._prepare_context(raw)
                with _preserve_module_modes(self.context_encoder), torch.no_grad():
                    encoded = self.context_encoder(context)
                for index, item in enumerate(subset):
                    count = int(raw.ptr[index + 1] - raw.ptr[index])
                    node_cpu = (
                        encoded.node_embeddings[index, :count]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    cpu_nodes[item.graph_id] = node_cpu
                    candidate_nodes[item.graph_id] = torch.from_numpy(node_cpu).to(self.device)
                    candidate_masses[item.graph_id] = torch.ones(
                        (1, count), dtype=encoded.node_embeddings.dtype, device=self.device
                    )
                    candidate_roots[item.graph_id] = (
                        int(item.data.target_node_index.reshape(-1)[0])
                        if self.is_node_task
                        else -1
                    )
            structure_started = time.perf_counter()
            if self._needs_structure:
                for item in ordered:
                    data = item.data.clone()
                    data.graph_id = item.graph_id
                    single = Batch.from_data_list([data]).to(self.device)
                    topo = build_batch_topology(self._topology_cache, [item.graph_id], single)
                    candidate_structures[item.graph_id] = self._full_structure(single, topo)
                    cpu_structures[item.graph_id] = (
                        candidate_structures[item.graph_id]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                        .reshape(-1)
                    )
            structure_seconds = time.perf_counter() - structure_started
            if artifact is not None:
                artifact.parent.mkdir(parents=True, exist_ok=True)
                rows = [cpu_nodes[item.graph_id] for item in ordered]
                offsets = np.concatenate(([0], np.cumsum([row.shape[0] for row in rows]))).astype(
                    np.int64
                )
                packed = np.concatenate(rows, axis=0).astype(np.float32)
                roots = np.asarray(
                    [candidate_roots[item.graph_id] for item in ordered], dtype=np.int64
                )
                masses = np.ones(int(offsets[-1]), dtype=np.float32)
                if self._needs_structure:
                    structures = np.concatenate(
                        [cpu_structures[item.graph_id] for item in ordered]
                    ).astype(np.float32)
                    structure_offsets = np.concatenate(
                        (
                            [0],
                            np.cumsum(
                                [
                                    row.size
                                    for row in (cpu_structures[item.graph_id] for item in ordered)
                                ]
                            ),
                        )
                    ).astype(np.int64)
                else:
                    structures = np.empty(0, dtype=np.float32)
                    structure_offsets = np.zeros(len(ordered) + 1, dtype=np.int64)
                digest = hashlib.sha256()
                for array in (packed, offsets, roots, masses, structure_offsets, structures):
                    digest.update(np.ascontiguousarray(array).tobytes())
                metadata = {
                    **cache_key_payload,
                    "cache_key": key,
                    "dtype": "float32",
                    "arrays_sha256": digest.hexdigest(),
                    "encoding_seconds": time.perf_counter() - encoding_started,
                    "within_example_structure_seconds": structure_seconds,
                    "cached_node_mass": "unit_mass_per_full_example_node",
                    "cached_full_structure": bool(self._needs_structure),
                }
                temp = artifact.with_suffix(".npz.tmp")
                with temp.open("wb") as handle:
                    np.savez_compressed(
                        handle,
                        nodes=packed,
                        offsets=offsets,
                        root_indices=roots,
                        masses=masses,
                        structure_offsets=structure_offsets,
                        structures=structures,
                        metadata=np.frombuffer(
                            json.dumps(metadata, sort_keys=True, default=str).encode(),
                            dtype=np.uint8,
                        ),
                    )
                    handle.flush()
                    os.fsync(handle.fileno())
                temp.replace(artifact)
        self._candidate_encoding_metadata = {
            "cache_hit": disk_cache_hit,
            "cache_source": "disk" if disk_cache_hit else "computed",
            "lookup_seconds": time.perf_counter() - cache_lookup_started,
            "encoding_seconds": float(metadata.get("encoding_seconds", 0.0))
            if disk_cache_hit
            else float(time.perf_counter() - encoding_started),
            "within_example_structure_seconds": float(
                metadata.get("within_example_structure_seconds", 0.0)
            )
            if disk_cache_hit
            else float(structure_seconds),
            "candidate_count": len(ids),
            "node_count": sum(int(item.data.num_nodes) for item in ordered),
            "cache_file_bytes": (
                artifact.stat().st_size if artifact is not None and artifact.exists() else 0
            ),
        }
        result: dict[str, ComparisonView] = {}
        for item in ordered:
            hidden = candidate_nodes[item.graph_id]
            validity = torch.ones((1, hidden.size(0)), dtype=torch.bool, device=self.device)
            root = None
            if self.is_node_task:
                root = torch.tensor(
                    [candidate_roots[item.graph_id]], dtype=torch.long, device=self.device
                )
            structure = candidate_structures.get(item.graph_id)
            result[item.graph_id] = ComparisonView(
                node_embeddings=hidden.unsqueeze(0),
                node_validity=validity,
                node_mass=candidate_masses[item.graph_id].to(hidden.dtype),
                root_index=root,
                structure=structure,
            )
        self._candidate_view_cache = result
        self._candidate_view_state_hash = key
        return result

    def _local_roots(self, batch: Batch) -> Tensor | None:
        if not self.is_node_task:
            return None
        return target_node_positions(batch) - batch.ptr[:-1]

    def _node_participation(self, mask: dict[str, Any], batch: Batch) -> Tensor:
        n_max = int((batch.ptr[1:] - batch.ptr[:-1]).max())
        hard, soft = endpoint_membership(mask["b"], mask["y"], mask["topo"], n_max)
        if self.is_node_task:
            roots = self._local_roots(batch)
            rows = torch.arange(int(batch.num_graphs), device=batch.x.device)
            hard[rows, roots] = 1.0
            soft[rows, roots] = 1.0
        return hard + soft - soft.detach()

    """
    Step 3: Twin rationale masking.

    Score each unique undirected edge using the role-specific
    instance or prototype masker.

    For an edge e = (u, v), construct

        r_e = [h_u + h_v, |h_u - h_v|]
        l_e = M_role(r_e)
        p_e = sigmoid(l_e)

    During training, sample Binary-Concrete edge gates:

        y_e = sigmoid((l_e + epsilon_e) / tau)
        b_e = 1[y_e > 0.5]
        b_e_ST = b_e + y_e - stopgrad(y_e)

    During evaluation, select the top-k edges, where

        k = round(sum_e p_e)

    subject to the task-specific minimum and valid-edge count.

    Instance and prototype maskers have independent parameters.

    Returns edge logits, probabilities, hard selections,
    straight-through gates, and topology information.
    """
    def _score_mask(
        self,
        role: str,
        context: NodeEncoding,
        topology: EdgeTopology,
        *,
        training: bool,
        generator: torch.Generator | None,
        override: Tensor | None,
    ) -> dict[str, Any]:
        masker = self.instance_masker if role == "instance" else self.prototype_masker
        representations, valid = edge_representations(context.node_embeddings, topology)
        logits = masker(representations).masked_fill(~valid, float("-inf"))
        probabilities = torch.sigmoid(logits)
        fallback: Tensor | int = 0
        if training:
            y, hard, hard_st = gumbel_sigmoid_sample(logits, self.tau, generator)
        else:
            y = probabilities
            hard = mass_matched_topk_mask(
                probabilities, valid, min_edges=0 if self.is_node_task else 1
            )
            hard_st = hard
        fallback_by_graph = (hard.sum(dim=-1) == 0) & valid.any(dim=-1)
        if not self.is_node_task:
            hard, fallback = empty_graph_fallback(hard, logits, valid)
            hard_st = hard + y - y.detach() if training else hard
        else:
            fallback_by_graph = torch.zeros_like(fallback_by_graph)
        if override is not None:
            if training:
                raise RuntimeError("mask_override is evaluation-only")
            if override.shape != hard.shape:
                raise ValueError(f"mask_override[{role}] has incorrect shape")
            hard = (override.to(hard.device) > 0.5) & valid
            hard_st = hard
        return {
            "active": True,
            "logits": logits,
            "p": probabilities,
            "y": y,
            "b": hard,
            "b_st": hard_st,
            "valid_e": valid,
            "topo": topology,
            "fallback": fallback,
            "fallback_by_graph": fallback_by_graph,
            "membership": None,
            "rho_p": (probabilities * valid).sum(-1) / valid.sum(-1).clamp_min(1),
        }

    def _select_feature_output(
        self,
        context: NodeEncoding,
        batch: Batch,
        *,
        active: bool,
        generator: torch.Generator | None,
        training: bool,
    ) -> FeatureSelectionOutput | None:
        if not self.feature_selection_enabled or not active:
            return None
        roots = self._local_roots(batch)
        rows = torch.arange(int(batch.num_graphs), device=batch.x.device)
        target_context = context.node_embeddings[rows, roots]
        return self.feature_selector(
            target_context, generator=generator, deterministic=not training
        )

    def _view(
        self,
        encoding: NodeEncoding,
        batch: Batch,
        *,
        membership: Tensor | None,
        structure: Tensor | None,
    ) -> ComparisonView:
        validity = encoding.node_validity
        return ComparisonView(
            node_embeddings=encoding.node_embeddings,
            node_validity=validity,
            node_mass=role_node_mass(
                validity, membership=membership, anchors_local=self._local_roots(batch)
            ),
            root_index=self._local_roots(batch),
            structure=structure,
        )

    @staticmethod
    def _flatten_node_membership(batch: Batch, membership: Tensor) -> Tensor:
        counts = (batch.ptr[1:] - batch.ptr[:-1]).detach().cpu().tolist()
        return torch.cat(
            [membership[index, : int(count)] for index, count in enumerate(counts)], dim=0
        )

    def _full_structure(self, batch: Batch, topology: EdgeTopology) -> Tensor | None:
        if not self._needs_structure:
            return None
        n_max = int((batch.ptr[1:] - batch.ptr[:-1]).max())
        retained = torch.zeros(
            (int(batch.num_graphs), max(int(topology.num_undirected_max), 1)),
            device=batch.x.device,
        )
        if topology.uid_local.numel():
            retained[topology.uid_graph, topology.uid_local] = 1.0
        return rationale_geodesic_cost(
            retained, topology, n_max, max_hops=self._structure_max_hops
        )

    """
    Step 4: Rationale construction and re-encoding.

    Construct the selected instance or prototype rationale
    and encode it using the shared rationale encoder E_R.

        R_I    = Mask_I(G)
        R_P,ck = Mask_P(P_ck)

        H_I^R    = E_R(R_I)
        H_P,ck^R = E_R(R_P,ck)

    During training:
        - Preserve the original graph topology.
        - Apply straight-through binary edge gates.
        - Supply differentiable node participation weights.
        - Apply relaxed feature gates when enabled.

    During evaluation:
        - Extract the literal retained subgraph.
        - Relabel retained nodes.
        - Apply deterministic binary feature gates.
        - Encode without edge gates.

    The instance and prototype roles share E_R, which is
    distinct from the full-context encoder E_F.

    Returns:
        encoding: Rationale node embeddings.
        rationale_batch: Graph used for rationale encoding.
        membership: Node participation weights.
        structure: Optional structural cost matrix.
    """
    def _encode_masked_role(
        self,
        role: str,
        original_batch: Batch,
        context: NodeEncoding,
        mask: dict[str, Any],
        *,
        training: bool,
    ) -> tuple[NodeEncoding, Batch, Tensor, Tensor | None]:
        feature_output = mask.get("feature")
        if training:
            rationale_batch = original_batch.clone()
            membership = mask["membership"]
            gates = arc_gates_from_undirected(mask["b_st"], mask["topo"])
        else:
            topology = mask["topo"]
            keep_arcs = mask["b"][topology.arc_graph, topology.arc_uid].bool()
            anchors = target_node_positions(original_batch) if self.is_node_task else None
            rationale_batch = build_rationale_batch(original_batch, keep_arcs, anchors)
            counts = rationale_batch.ptr[1:] - rationale_batch.ptr[:-1]
            width = int(counts.max())
            membership = (
                torch.arange(width, device=rationale_batch.x.device)[None, :] < counts[:, None]
            ).to(rationale_batch.x.dtype)
            gates = None
        rationale_batch.x = prepare_rationale_features(
            rationale_batch,
            task=self.task,
            feature_gates=(
                None
                if feature_output is None
                else (
                    feature_output.relaxed_gates
                    if training
                    else feature_output.hard_deterministic_gates.to(rationale_batch.x.dtype)
                )
            ),
        )
        encoding = self.rationale_encoder(
            rationale_batch,
            edge_gate=gates,
            node_participation=self._flatten_node_membership(rationale_batch, membership),
        )
        if training:
            structure = (
                self._rationale_structure(mask, int(encoding.node_validity.size(1)))
                if self._needs_structure
                else None
            )
        else:
            ids = [str(value) for value in rationale_batch.graph_id]
            # A rationale shares its source graph ID but has a different edge
            # set; never reuse the full-graph topology for this subgraph.
            rationale_topology = build_batch_topology(EdgeTopologyCache(), ids, rationale_batch)
            structure = self._full_structure(rationale_batch, rationale_topology)
        return encoding, rationale_batch, membership, structure

    def _rationale_structure(self, mask: dict[str, Any], node_count: int) -> Tensor:
        return rationale_geodesic_cost(
            mask["b"],
            mask["topo"],
            node_count,
            max_hops=self._structure_max_hops,
        )

    def forward(
        self,
        batch: Batch,
        *,
        state: tuple[str, str] | None = None,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
        mask_override: dict[str, Tensor] | None = None,
    ) -> PredictionOutput:
        return self.forward_detailed(
            batch,
            state=state,
            deterministic=deterministic,
            generator=generator,
            mask_override=mask_override,
        )["prediction"]
    
    def forward_detailed(
        self,
        batch: Batch,
        *,
        state: tuple[str, str] | None = None,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
        mask_override: dict[str, Tensor] | None = None,
    ) -> dict[str, Any]:
        if mask_override is not None and self.training:
            raise RuntimeError("mask_override is evaluation-only")
        stage = self._active_stage
        if state is None:
            current_state = ("full", "full") if stage is None else stage.state
        else:
            current_state = state
        if any(value not in ("full", "learned") for value in current_state):
            raise ValueError("state entries must be 'full' or 'learned'")
        is_training_sample = self.training and not deterministic
        prototype_batch = self._prototype_batch()
        context_i, context_p, topo_i, topo_p = self._context_pass(batch, prototype_batch)
        exclude = self.self_match_exclusion(batch)
        active_i, active_p = current_state[0] == "learned", current_state[1] == "learned"
        if (active_i or active_p) and not bool(self.rationale_initialized):
            self.ensure_rationale_initialized(
                stage.stage_id if stage is not None else "direct_forward"
            )

        mask_outputs: dict[str, dict[str, Any]] = {
            "instance": {"active": active_i, "topo": topo_i, "feature": None},
            "prototype": {"active": active_p, "topo": topo_p, "feature": None},
        }
        for role, context, topology, active in (
            ("instance", context_i, topo_i, active_i),
            ("prototype", context_p, topo_p, active_p),
        ):
            if not active:
                continue
            output = self._score_mask(
                role,
                context,
                topology,
                training=is_training_sample,
                generator=generator,
                override=None if mask_override is None else mask_override.get(role),
            )
            role_batch = batch if role == "instance" else prototype_batch
            output["membership"] = self._node_participation(output, role_batch)
            if self.is_node_task:
                output.update(
                    target_anchor_diagnostics(
                        output["b"],
                        topology,
                        self._local_roots(role_batch),
                        int((role_batch.ptr[1:] - role_batch.ptr[:-1]).max()),
                    )
                )
            output["feature"] = self._select_feature_output(
                context,
                role_batch,
                active=True,
                generator=generator,
                training=is_training_sample,
            )
            mask_outputs[role] = output

        if active_i:
            encoded_i, rationale_batch_i, membership_i, structure_i = self._encode_masked_role(
                "instance", batch, context_i, mask_outputs["instance"], training=is_training_sample
            )
            view_i = self._view(
                encoded_i, rationale_batch_i, membership=membership_i, structure=structure_i
            )
        else:
            encoded_i = context_i
            rationale_batch_i = batch
            membership_i = None
            view_i = self._view(
                context_i,
                batch,
                membership=None,
                structure=self._full_structure(batch, topo_i),
            )

        if active_p:
            encoded_p, rationale_batch_p, membership_p, structure_p = self._encode_masked_role(
                "prototype",
                prototype_batch,
                context_p,
                mask_outputs["prototype"],
                training=is_training_sample,
            )
            view_p = self._view(
                encoded_p, rationale_batch_p, membership=membership_p, structure=structure_p
            )
        else:
            encoded_p = context_p
            rationale_batch_p = prototype_batch
            membership_p = None
            view_p = self._view(
                context_p,
                prototype_batch,
                membership=None,
                structure=self._full_structure(prototype_batch, topo_p),
            )

        """
        Step 5: Instance-prototype similarity computation.

        Compare each instance rationale with every prototype rationale
        using their shared rationale-encoder representations.

        For graph classification, compute weighted-sum readouts:

            z_i  = sum_v m_iv * h_iv^R
            z_ck = sum_u m_cku * h_cku^R

        For node classification, use the target-node embeddings.

        The primary geometry is cosine similarity:

            s_ick = cosine(z_i, z_ck)

        An alternative geometry uses squared Euclidean distance:

            d_ick = ||z_i - z_ck||^2
            s_ick = -d_ick

        The output contains similarity scores and distances with
        shape [B, C, K], where B is the number of instances,
        C the number of classes, and K the prototypes per class.

        This step computes individual prototype similarities.
        """
        result = self.similarity(
            view_i, view_p, num_classes=self.num_classes, k_per_class=self.k_per_class
        )

        """Step 6: Prototype score aggregation and classification.

        Aggregate instance-prototype similarities into class scores.

        For the nonnegative aggregator:

            w_ck = softplus(alpha_ck)
            S_ic = beta_c + sum_k w_ck * s_ick

        The weights are initialized to 1/K, and class biases
        are initialized to zero.

        Convert class scores into probabilities:

            p_ic = softmax(S_i)_c
            y_hat_i = argmax_c p_ic

        During training, exclude prototype parents that represent
        the same training example as the input. Excluded prototypes
        contribute zero to their class scores.

        Returns a PredictionOutput containing:
            weights: Prototype contribution weights.
            attribution: Weighted prototype similarities [B,C,K].
            class_scores: Unnormalized class scores [B,C].
            probabilities: Predicted class probabilities [B,C].
            predictions: Predicted class labels [B].
        """
        prediction = self.predictor(result.score, exclude=exclude)

        return {
            "state": current_state,
            "instance_mask_active": active_i,
            "prototype_mask_active": active_p,
            "instance_encoding": encoded_i,
            "prototype_encoding": encoded_p,
            "instance_batch": rationale_batch_i,
            "prototype_batch": rationale_batch_p,
            "instance_view": view_i,
            "prototype_view": view_p,
            "similarity": result,
            "similarities": result.score,
            "distances": result.distance,
            "prediction": prediction,
            "exclusion_mask": exclude,
            "mask_outputs": mask_outputs,
            "architecture_events": list(self.architecture_events),
            "selection_geometry": dict(self._selection_geometry_metadata),
        }

    def _batchify_eval(self, data_list: list[Data]) -> Batch:
        for data in data_list:
            if not hasattr(data, "graph_id"):
                raise ValueError("evaluation examples require graph_id")
            if self.is_node_task and getattr(data, "target_node_index", None) is None:
                raise ValueError("node-task examples require target_node_index")
        return Batch.from_data_list(data_list)

    def get_bank_payload(self) -> dict[str, Any]:
        from .selection import bank_to_json

        if self.bank is None:
            raise RuntimeError("no prototype bank is initialized")
        return bank_to_json(self.bank)

    def load_bank_payload(self, payload: dict[str, Any]) -> None:
        from .selection import restore_bank

        if not self._prototype_candidates:
            raise RuntimeError("cannot restore bank before candidates are initialized")
        self.bank = restore_bank(self._prototype_candidates, payload)
        self._prepare_self_match()
        self._prototype_batch_cache.clear()
        self._frozen_context_cache.clear()
        self._candidate_view_cache.clear()
        self._candidate_view_state_hash = None
        self._precompute_topologies()
