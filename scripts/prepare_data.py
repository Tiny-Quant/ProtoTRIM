#!/usr/bin/env python
"""Prepare the supported public benchmark datasets.

Usage:
    uv run python scripts/prepare_data.py --dataset mutag
    uv run python scripts/prepare_data.py --dataset ba2motifs --source /path/to/BA_2Motifs.pkl

MUTAG is acquired through PyTorch Geometric's official TUDataset downloader.
BA-2Motifs is a pinned local pickle with no wired public downloader: the
artifact must be supplied explicitly and is verified against the repository's
pinned SHA-256 before it is installed.  Nothing is downloaded twice: an
already valid artifact is left untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_NAME = "prototrim2_manifest.json"
MANIFEST_SCHEMA = "prototrim2.dataset_manifest.v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(directory: Path, payload: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / MANIFEST_NAME
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def _display_path(path: Path) -> str:
    """Repository-relative path when possible, never an essential absolute id."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def prepare_mutag(root: Path) -> dict:
    from prototrim2.data.benchmarks import load_mutag, mutag_content_sha256

    candidates, num_classes = load_mutag(str(root))
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "dataset": "mutag",
        "task": "graph_classification",
        "source": "torch_geometric.datasets.TUDataset(name='MUTAG')",
        "root": str(root),
        "num_graphs": len(candidates),
        "num_classes": int(num_classes),
        "input_dim": int(candidates[0].data.x.size(1)),
        "edge_dim": (
            None
            if candidates[0].data.edge_attr is None
            else int(candidates[0].data.edge_attr.size(1))
        ),
        "content_sha256": mutag_content_sha256(candidates),
        "preparation": {"downloaded_if_missing": True, "deterministic": True},
    }
    target = _write_manifest(root / "MUTAG", manifest)
    return {**manifest, "manifest": _display_path(target)}


def prepare_ba2motifs(root: Path, source: Path | None) -> dict:
    from prototrim2.config import BA2MOTIFS_ARTIFACT_SHA256

    target = root / "ba2motifs" / "BA_2Motifs.pkl"
    expected = BA2MOTIFS_ARTIFACT_SHA256
    if source is not None:
        source = Path(source)
        if not source.is_file():
            raise SystemExit(f"--source artifact not found: {source}")
        observed = _sha256_file(source)
        if observed != expected:
            raise SystemExit(
                f"{source} is not the pinned BA-2Motifs artifact: expected SHA-256 "
                f"{expected}, observed {observed}"
            )
        if target.is_file() and _sha256_file(target) == expected:
            print(f"BA-2Motifs artifact already prepared at {target} (verified).")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            shutil.copyfile(source, temporary)
            temporary.replace(target)
            print(f"Installed BA-2Motifs artifact at {target}.")
    if not target.is_file():
        raise SystemExit(
            "BA-2Motifs is a pinned pickle that is not committed and has no wired "
            "public downloader.\n"
            f"Expected artifact: {target}\n"
            f"Expected SHA-256:  {expected}\n"
            "Supply it explicitly (for example from a DIG/PGExplainer BA-2Motifs "
            "distribution):\n"
            "  uv run python scripts/prepare_data.py --dataset ba2motifs "
            "--source /path/to/BA_2Motifs.pkl"
        )
    observed = _sha256_file(target)
    if observed != expected:
        raise SystemExit(
            f"Existing BA-2Motifs artifact has the wrong SHA-256: expected {expected}, "
            f"observed {observed} ({target})"
        )
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "dataset": "ba2motifs",
        "task": "graph_classification",
        "source": "pinned DIG/PGExplainer BA_2Motifs.pkl supplied by the user",
        "root": str(root),
        "artifact": str(target),
        "artifact_sha256": observed,
        "preparation": {"verified_sha256": True, "downloaded": False},
    }
    written = _write_manifest(root / "ba2motifs", manifest)
    return {**manifest, "manifest": _display_path(written)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, choices=("mutag", "ba2motifs"))
    parser.add_argument("--root", default="data", help="Dataset root directory (default: data)")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Existing BA-2Motifs.pkl to verify and install",
    )
    args = parser.parse_args(argv)
    root = Path(args.root)
    if args.dataset == "mutag":
        summary = prepare_mutag(root)
    else:
        summary = prepare_ba2motifs(root, args.source)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
