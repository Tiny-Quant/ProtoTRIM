#!/usr/bin/env python
"""Regenerate the tracked CLI smoke fixture.

Writes ``tests/fixtures/smoke_dataset/dataset.pt`` and
``tests/fixtures/smoke_split.json``: a deterministic, redistributable synthetic
motif graph dataset (two classes, node/edge rationale truth).  The smoke test
only consumes the fixture, so it does not import torch itself.

Run after intentionally changing the synthetic data:
    uv run python scripts/make_smoke_fixture.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures"
NODE_FEATURES = 6
BASE_NODES = 15
TOTAL_NODES = 20
GRAPHS = 24


def synthetic_motif_graphs() -> list[Data]:
    """Two classes distinguished by a planted motif, with node/edge truth.

    Class 0 plants a 5-cycle on nodes 15..19, class 1 a 5-node "house".  The
    base graph is a reciprocated ring on nodes 0..14 and the motif is attached
    to it, so every graph is connected and has real structure.
    """
    graphs: list[Data] = []
    for index in range(GRAPHS):
        label = index % 2
        generator = torch.Generator().manual_seed(1000 + index)
        x = torch.randn(TOTAL_NODES, NODE_FEATURES, generator=generator)
        undirected = [(node, (node + 1) % BASE_NODES) for node in range(BASE_NODES)]
        undirected.append((BASE_NODES - 1, BASE_NODES))
        if label == 0:
            undirected += [(15, 16), (16, 17), (17, 18), (18, 19), (19, 15)]
        else:
            undirected += [(15, 16), (16, 17), (17, 18), (18, 15), (15, 19), (19, 18)]
        arcs = undirected + [(v, u) for u, v in undirected]
        edge_index = torch.tensor(arcs, dtype=torch.long).t().contiguous()
        x[BASE_NODES:, 0] += 2.0 if label == 0 else -2.0

        node_truth = torch.zeros(TOTAL_NODES, dtype=torch.bool)
        node_truth[BASE_NODES:] = True
        edge_truth = torch.tensor(
            [u >= BASE_NODES and v >= BASE_NODES for u, v in arcs], dtype=torch.bool
        )
        data = Data(x=x, edge_index=edge_index, y=torch.tensor([label]))
        data.graph_id = f"syn_{index:04d}"
        data.node_truth = node_truth
        data.edge_truth = edge_truth
        graphs.append(data)
    return graphs


def smoke_split() -> dict[str, list[str]]:
    return {
        "train": [f"syn_{index:04d}" for index in range(12)],
        "validation": [f"syn_{index:04d}" for index in range(12, 16)],
        "test": [f"syn_{index:04d}" for index in range(16, 20)],
    }


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    FIXTURE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        source = work / "graphs.pt"
        torch.save(synthetic_motif_graphs(), source)
        _load_script("import_data").import_graph(
            SimpleNamespace(
                input=str(source), output=str(work / "dataset"), trusted=True, force=True
            )
        )
        target = FIXTURE / "smoke_dataset"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "dataset" / "dataset.pt", target / "dataset.pt")
    (FIXTURE / "smoke_split.json").write_text(
        json.dumps(smoke_split(), indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {target / 'dataset.pt'} and {FIXTURE / 'smoke_split.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
