"""Source provenance for atomic runs.

Provenance is recorded in ``run_manifest.json`` under ``source``. It is NOT part
of the run identity: ``run_id`` and ``experiment_signature`` are computed from the
resolved configuration only (see ``identity.py``), so changing the source
fingerprint never changes identity. Identity answers "same science?";
provenance answers "which code produced these numbers?".
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PACKAGE_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_DIR.parents[1]


def _git(args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def tracked_source_sha256(package_dir: Path = PACKAGE_DIR) -> str:
    """SHA-256 over every ``.py`` file of the package, path-sorted, bytes included."""
    digest = hashlib.sha256()
    for path in sorted(package_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(package_dir)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def source_identity() -> dict[str, Any]:
    """Provenance block written to ``run_manifest.json``."""
    base_commit = _git(["rev-parse", "HEAD"])
    status = _git(["status", "--porcelain", "--", "src/prototrim2"])
    diff = _git(["diff", "HEAD", "--", "src/prototrim2"])
    cuda_version = torch.version.cuda
    return {
        "base_commit": base_commit.strip() if base_commit else None,
        "package_path": str(Path(__file__).resolve()),
        "package_path_is_repository_source": str(PACKAGE_DIR)
        == str(REPOSITORY_ROOT / "src" / "prototrim2"),
        "tracked_source_sha256": tracked_source_sha256(),
        "tracked_diff_sha256": (
            hashlib.sha256(diff.encode("utf-8")).hexdigest() if diff is not None else None
        ),
        "dirty_tracked_source": bool(status and status.strip()),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": cuda_version,
        "numpy": np.__version__,
        "threads": {
            "torch_num_threads": int(torch.get_num_threads()),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
    }
