"""Benchmark dataset adapters: MUTAG and the pinned BA-2Motifs artifact."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset

from ..config import DatasetConfig
from ..model.selection import GraphCandidate
from .bundle import DatasetBundle, sha256_file


MUTAG_ATOM_NAMES = ("C", "N", "O", "F", "I", "Cl", "Br")
MUTAG_BOND_NAMES = ("aromatic", "single", "double", "triple")
EXPECTED_NODE_FEATURE_DIM = len(MUTAG_ATOM_NAMES)
EXPECTED_EDGE_FEATURE_DIM = len(MUTAG_BOND_NAMES)

# ---------------------------------------------------------------------------
# Canonical BA-2Motifs constants (DIG / PGExplainer artifact).
#
# These are PROPERTIES OF THE PINNED FILE, verified on every load rather than
# asserted against a second adapter.  Class 0 is the 5-cycle and class 1 is
# the house; this is the literature convention and is INVERTED relative to
# the retired runtime generator, so every table and figure must carry the
# class-name map.
# ---------------------------------------------------------------------------
BA2MOTIFS_CYCLE_CLASS = 0
BA2MOTIFS_HOUSE_CLASS = 1
BA2MOTIFS_CYCLE_DIRECTED_ARCS = 10
BA2MOTIFS_HOUSE_DIRECTED_ARCS = 12
BA2MOTIFS_CLASS_NAMES = {
    str(BA2MOTIFS_CYCLE_CLASS): "cycle",
    str(BA2MOTIFS_HOUSE_CLASS): "house",
}
BA2MOTIFS_NUM_GRAPHS = 1000
BA2MOTIFS_NUM_NODES = 25
BA2MOTIFS_MOTIF_START = 20
BA2MOTIFS_FEATURE_DIM = 10
BA2MOTIFS_FEATURE_VALUE = 0.1
BA2MOTIFS_MOTIF_ARCS = {
    BA2MOTIFS_CYCLE_CLASS: BA2MOTIFS_CYCLE_DIRECTED_ARCS,
    BA2MOTIFS_HOUSE_CLASS: BA2MOTIFS_HOUSE_DIRECTED_ARCS,
}


def load_mutag(root: str = "data") -> tuple[list[GraphCandidate], int]:
    """Load MUTAG and return (candidates, num_classes)."""
    dataset = TUDataset(root=root, name="MUTAG")

    node_feature_dim = int(dataset[0].x.size(1))
    edge_attr0 = dataset[0].edge_attr
    edge_feature_dim = int(edge_attr0.size(1)) if edge_attr0 is not None else None
    if node_feature_dim != EXPECTED_NODE_FEATURE_DIM:
        raise ValueError(
            f"MUTAG node-feature dimension {node_feature_dim} does not match expected "
            f"{EXPECTED_NODE_FEATURE_DIM}"
        )
    if edge_feature_dim != EXPECTED_EDGE_FEATURE_DIM:
        raise ValueError(
            f"MUTAG edge-feature dimension {edge_feature_dim} does not match expected "
            f"{EXPECTED_EDGE_FEATURE_DIM}"
        )

    candidates: list[GraphCandidate] = []
    for index, data in enumerate(dataset):
        candidates.append(
            GraphCandidate(
                graph_id=f"mutag_{index:04d}",
                label=int(data.y.item()),
                data=Data(
                    x=data.x.detach().clone(),
                    edge_index=data.edge_index.detach().clone(),
                    edge_attr=(
                        data.edge_attr.detach().clone() if data.edge_attr is not None else None
                    ),
                    y=data.y.detach().clone().reshape(()),
                ),
            )
        )

    num_classes = len({item.label for item in candidates})
    return candidates, num_classes


def load_mutag_data(root: str = "data") -> tuple[list[Data], int, int | None]:
    """Load MUTAG and return (list of PyG Data, num_classes, edge_dim)."""
    candidates, num_classes = load_mutag(root)
    edge_dim = EXPECTED_EDGE_FEATURE_DIM if candidates[0].data.edge_attr is not None else None
    return [item.data for item in candidates], num_classes, edge_dim


def mutag_content_sha256(candidates: list[GraphCandidate]) -> str:
    """Canonical ordered-content fingerprint for the 188 graph examples."""
    digest = hashlib.sha256()
    for candidate in sorted(candidates, key=lambda item: item.graph_id):
        digest.update(candidate.graph_id.encode("utf-8"))
        digest.update(str(int(candidate.label)).encode("ascii"))
        for name in ("x", "edge_index", "edge_attr"):
            value = getattr(candidate.data, name, None)
            if value is None:
                digest.update(f"{name}=none".encode("ascii"))
                continue
            tensor = value.detach().contiguous().cpu()
            digest.update(name.encode("ascii"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _mutag_bundle(config: DatasetConfig) -> DatasetBundle:
    candidates, num_classes = load_mutag(config.root)
    first = candidates[0].data
    content_hash = mutag_content_sha256(candidates)
    if config.content_sha256 is not None and config.content_sha256 != content_hash:
        raise ValueError(
            "MUTAG content SHA-256 mismatch: "
            f"expected {config.content_sha256}, observed {content_hash}"
        )
    return DatasetBundle(
        name="mutag",
        task="graph_classification",
        examples=candidates,
        num_classes=num_classes,
        input_dim=int(first.x.size(1)),
        edge_dim=int(first.edge_attr.size(1)) if first.edge_attr is not None else None,
        metadata={
            "source": "TUDataset/MUTAG",
            "num_examples": len(candidates),
            "canonical_content_sha256": content_hash,
        },
    )


def _ba2motifs_bundle(config: DatasetConfig) -> DatasetBundle:
    """Load the pinned canonical BA-2Motifs artifact with exact planted truth.

    The artifact is the DIG / PGExplainer ``BA_2Motifs.pkl``: 1000 graphs of
    exactly 25 nodes, 500 per class, with CONSTANT ``0.1`` 10-dimensional node
    features.  Nodes ``20..24`` are the planted motif; class 0 is the 5-cycle
    (10 directed intra-motif arcs) and class 1 is the house (12).  The single
    arc pair attaching the motif to the Barabasi-Albert base is NOT part of
    the rationale truth.

    Nothing here is random: the dataset is read, verified, and converted.  The
    SHA-256 is checked on every load, so a silent upstream change can never
    alter a motif-AUC number without also changing the run identity.
    """
    provenance = config.ba2motifs
    if provenance is None:
        raise ValueError("dataset.ba2motifs artifact provenance is required for 'ba2motifs'")

    artifact = Path(provenance.artifact_path)
    if not artifact.is_file():
        raise FileNotFoundError(f"canonical BA-2Motifs artifact not found at {artifact}")
    observed_sha = sha256_file(artifact)
    if observed_sha != provenance.artifact_sha256:
        raise ValueError(
            f"BA-2Motifs artifact SHA-256 mismatch for {artifact}: "
            f"expected {provenance.artifact_sha256}, observed {observed_sha}"
        )

    with artifact.open("rb") as handle:
        raw = pickle.load(handle)
    if not (isinstance(raw, tuple) and len(raw) == 3):
        raise ValueError(
            "canonical BA-2Motifs artifact must be a (adjacency, features, "
            f"labels) triple, got {type(raw).__name__}"
        )
    adjacency, features, labels = (np.asarray(item) for item in raw)
    if adjacency.shape != (BA2MOTIFS_NUM_GRAPHS, BA2MOTIFS_NUM_NODES, BA2MOTIFS_NUM_NODES):
        raise ValueError(
            f"canonical BA-2Motifs adjacency must be "
            f"({BA2MOTIFS_NUM_GRAPHS}, {BA2MOTIFS_NUM_NODES}, "
            f"{BA2MOTIFS_NUM_NODES}), got {adjacency.shape}"
        )
    if features.shape != (BA2MOTIFS_NUM_GRAPHS, BA2MOTIFS_NUM_NODES, BA2MOTIFS_FEATURE_DIM):
        raise ValueError(
            f"canonical BA-2Motifs features must be "
            f"({BA2MOTIFS_NUM_GRAPHS}, {BA2MOTIFS_NUM_NODES}, "
            f"{BA2MOTIFS_FEATURE_DIM}), got {features.shape}"
        )

    # Nodes 20..24 are the planted motif in every canonical graph.
    node_truth_template = np.zeros(BA2MOTIFS_NUM_NODES, dtype=bool)
    node_truth_template[BA2MOTIFS_MOTIF_START:] = True

    candidates: list[GraphCandidate] = []
    truth: dict[str, dict[str, np.ndarray]] = {}
    example_metadata: dict[str, dict[str, Any]] = {}
    strata: dict[str, str] = {}
    label_counts: dict[int, int] = {}
    total_self_loops = 0

    for index in range(BA2MOTIFS_NUM_GRAPHS):
        graph_id = f"ba2motifs_{index:04d}"
        label = int(np.argmax(labels[index]))
        if str(label) not in BA2MOTIFS_CLASS_NAMES:
            raise ValueError(
                f"{graph_id}: unexpected class id {label}; canonical "
                f"BA-2Motifs defines {sorted(BA2MOTIFS_CLASS_NAMES)}"
            )
        motif_name = BA2MOTIFS_CLASS_NAMES[str(label)]
        label_counts[label] = label_counts.get(label, 0) + 1

        adjacency_matrix = adjacency[index]
        source, target = np.nonzero(adjacency_matrix != 0)
        edge_index = torch.from_numpy(np.stack([source, target]).astype(np.int64))

        # The rationale truth is exactly the intra-motif arcs; the attaching
        # arc has one endpoint outside the motif and is therefore false.
        edge_truth = (
            (source >= BA2MOTIFS_MOTIF_START)
            & (source < BA2MOTIFS_NUM_NODES)
            & (target >= BA2MOTIFS_MOTIF_START)
            & (target < BA2MOTIFS_NUM_NODES)
        )
        # The canonical artifact carries a small number of Barabasi-Albert
        # self-loops (40 arcs over the 1000 graphs), some of them on motif
        # nodes.  A self-loop (v, v) with v in the motif satisfies the
        # literature truth rule, so it is counted as a motif arc -- exactly
        # as in the DIG/GSAT reference.  Validate that the ONLY admissible
        # deviation from the planted arc count is such a self-loop.
        motif_block = adjacency_matrix[BA2MOTIFS_MOTIF_START:, BA2MOTIFS_MOTIF_START:]
        motif_self_loops = int(np.count_nonzero(np.diag(motif_block)))
        expected_arcs = BA2MOTIFS_MOTIF_ARCS[label] + motif_self_loops
        if int(edge_truth.sum()) != expected_arcs:
            raise ValueError(
                f"{graph_id}: class {label} ({motif_name}) must plant "
                f"{BA2MOTIFS_MOTIF_ARCS[label]} directed motif arcs plus "
                f"{motif_self_loops} self-loop(s), observed "
                f"{int(edge_truth.sum())}"
            )
        total_self_loops += motif_self_loops

        x = torch.from_numpy(features[index].astype(np.float32))
        if not bool(torch.all(x == torch.tensor(BA2MOTIFS_FEATURE_VALUE, dtype=torch.float32))):
            raise ValueError(
                f"{graph_id}: canonical BA-2Motifs node features must all equal "
                f"{BA2MOTIFS_FEATURE_VALUE}; the structure-only property of the "
                "benchmark depends on it"
            )

        data = Data(
            x=x,
            edge_index=edge_index,
            y=torch.tensor(label, dtype=torch.long),
            graph_id=graph_id,
        )
        candidates.append(GraphCandidate(graph_id, label, data))
        truth[graph_id] = {
            "node_truth": node_truth_template.copy(),
            "edge_truth": np.asarray(edge_truth, dtype=bool),
        }
        example_metadata[graph_id] = {
            "motif": motif_name,
            "class_name": motif_name,
        }
        strata[graph_id] = motif_name

    expected_per_class = BA2MOTIFS_NUM_GRAPHS // len(BA2MOTIFS_CLASS_NAMES)
    if sorted(label_counts.values()) != [expected_per_class, expected_per_class]:
        raise ValueError(
            f"canonical BA-2Motifs must be balanced "
            f"{expected_per_class}/{expected_per_class}, observed {label_counts}"
        )

    first = candidates[0].data
    metadata = {
        "source": "canonical DIG/PGExplainer BA_2Motifs.pkl",
        "num_examples": len(candidates),
        "class_names": dict(BA2MOTIFS_CLASS_NAMES),
        "artifact": {
            "path": str(artifact),
            "sha256": provenance.artifact_sha256,
            "num_graphs": BA2MOTIFS_NUM_GRAPHS,
            "num_nodes": BA2MOTIFS_NUM_NODES,
            "feature_dim": BA2MOTIFS_FEATURE_DIM,
            "feature_value": BA2MOTIFS_FEATURE_VALUE,
            "motif_nodes": [BA2MOTIFS_MOTIF_START, BA2MOTIFS_NUM_NODES],
        },
        "motif_self_loops": total_self_loops,
        "truth_provenance": {
            "node": "exact_planted_motif",
            "edge": "exact_planted_motif_index_rule",
        },
    }
    return DatasetBundle(
        name="ba2motifs",
        task="graph_classification",
        examples=candidates,
        num_classes=len(BA2MOTIFS_CLASS_NAMES),
        input_dim=int(first.x.size(1)),
        edge_dim=None,
        metadata=metadata,
        truth=truth,
        example_metadata=example_metadata,
        strata=strata,
    )



LOADERS = {
    "mutag": _mutag_bundle,
    "ba2motifs": _ba2motifs_bundle,
}
