"""The internal dataset contract shared by every ProtoTRIM2 adapter.

Every dataset is reduced to the same unit: a list of ``GraphCandidate``
examples plus the shapes and ground truth the runner needs.  Graph tasks
contribute whole graphs; node tasks contribute target-centred ego graphs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data


TruthProvider = Callable[[Data], dict[str, Any]]


@dataclass(frozen=True)
class DatasetBundle:
    """Everything the runner needs about one resolved dataset.

    ``examples`` are prototype-eligible units.  ``truth`` and
    ``example_metadata`` are keyed by ``graph_id``; they are deliberately kept
    off the ``Data`` objects so they can never reach the encoder.
    """

    name: str
    task: str
    examples: list[GraphCandidate]
    num_classes: int
    input_dim: int
    edge_dim: int | None
    metadata: dict[str, Any] = field(default_factory=dict)
    truth: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    example_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    strata: dict[str, str] = field(default_factory=dict)
    coordinates: dict[str, np.ndarray] = field(default_factory=dict)
    node_domains: dict[str, np.ndarray] = field(default_factory=dict)
    global_nodes: dict[str, np.ndarray] | None = None

    @property
    def has_truth(self) -> bool:
        return bool(self.truth)

    @property
    def has_slide(self) -> bool:
        """True when the dataset exposes a whole-section node table."""
        return self.global_nodes is not None

    def labels(self) -> list[int]:
        return [int(item.label) for item in self.examples]

    def stratum(self, graph_id: str) -> str:
        """Split stratum for one example; defaults to its class label."""
        if graph_id in self.strata:
            return self.strata[graph_id]
        for item in self.examples:
            if item.graph_id == graph_id:
                return f"class_{int(item.label)}"
        raise KeyError(graph_id)

    def truth_provider(self) -> TruthProvider | None:
        """Return a reporting truth provider, or ``None`` when no truth exists."""
        if not self.truth:
            return None
        truth = self.truth

        def provider(data: Data) -> dict[str, Any]:
            graph_id = str(getattr(data, "graph_id", ""))
            record = truth.get(graph_id)
            if record is None:
                return {}
            return {
                "node_truth": record.get("node_truth"),
                "edge_truth": record.get("edge_truth"),
            }

        return provider


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset_bundle(bundle: DatasetBundle, *, context: str = "dataset") -> None:
    """Check the internal dataset contract shared by every loader.

    Validates identifiers, feature/edge shapes and finiteness, label ranges,
    optional edge attributes, ground-truth alignment and slide tables.
    """
    if not bundle.examples:
        raise ValueError(f"{context}: no examples")
    ids = [item.graph_id for item in bundle.examples]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{context}: duplicate example identifiers")
    if bundle.input_dim < 1:
        raise ValueError(f"{context}: input_dim must be >= 1")
    by_id = {item.graph_id: item for item in bundle.examples}
    for item in bundle.examples:
        data = item.data
        if data.x is None or data.x.dim() != 2:
            raise ValueError(f"{context}: {item.graph_id} has no [N, F] node features")
        if int(data.x.size(1)) != bundle.input_dim:
            raise ValueError(
                f"{context}: {item.graph_id} feature dim {data.x.size(1)} "
                f"!= input_dim {bundle.input_dim}"
            )
        if not bool(torch.isfinite(data.x).all()):
            raise ValueError(f"{context}: {item.graph_id} has non-finite node features")
        edge_index = getattr(data, "edge_index", None)
        if edge_index is None or edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError(f"{context}: {item.graph_id} has no [2, E] edge_index")
        if edge_index.numel():
            if int(edge_index.min()) < 0 or int(edge_index.max()) >= int(data.num_nodes):
                raise ValueError(
                    f"{context}: {item.graph_id} edge_index is out of node range"
                )
        edge_attr = getattr(data, "edge_attr", None)
        if bundle.edge_dim is None:
            if edge_attr is not None:
                raise ValueError(f"{context}: {item.graph_id} has unexpected edge_attr")
        elif (
            edge_attr is None
            or edge_attr.size(0) != edge_index.size(1)
            or int(edge_attr.size(1)) != bundle.edge_dim
        ):
            raise ValueError(f"{context}: {item.graph_id} edge_attr does not match edges")
        if not 0 <= int(item.label) < bundle.num_classes:
            raise ValueError(
                f"{context}: {item.graph_id} label {item.label} outside "
                f"0..{bundle.num_classes - 1}"
            )
        if bundle.task == "node_classification" and getattr(
            data, "target_node_index", None
        ) is None:
            raise ValueError(f"{context}: {item.graph_id} lacks target_node_index")
    for graph_id, record in bundle.truth.items():
        if graph_id not in by_id:
            raise ValueError(f"{context}: truth for unknown example {graph_id}")
        data = by_id[graph_id].data
        node_truth = record.get("node_truth")
        edge_truth = record.get("edge_truth")
        if node_truth is not None and len(node_truth) != int(data.num_nodes):
            raise ValueError(f"{context}: {graph_id} node_truth length mismatch")
        if edge_truth is not None and len(edge_truth) != int(data.edge_index.size(1)):
            raise ValueError(f"{context}: {graph_id} edge_truth length mismatch")
    for graph_id, coordinates in bundle.coordinates.items():
        if graph_id not in by_id:
            raise ValueError(f"{context}: coordinates for unknown example {graph_id}")
        if np.asarray(coordinates).shape[0] != int(by_id[graph_id].data.num_nodes):
            raise ValueError(f"{context}: {graph_id} coordinate count mismatch")
    if bundle.global_nodes is not None:
        # Every per-node column must cover the same nodes; ``edges`` is an
        # edge list, not a per-node column.
        lengths = {
            len(value) for key, value in bundle.global_nodes.items() if key != "edges"
        }
        if len(lengths) > 1:
            raise ValueError(f"{context}: slide table columns have different lengths")
