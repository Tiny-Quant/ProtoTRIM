"""Reporting artifact completeness manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPORTING_MANIFEST_VERSION = "prototrim2.reporting.v1"
VALID_STATUSES = {"available", "unavailable", "failed"}


def validate_reporting_manifest(manifest: dict[str, Any], root: str | Path | None = None) -> None:
    if manifest.get("schema_version") != REPORTING_MANIFEST_VERSION:
        raise ValueError("unsupported reporting manifest schema")
    reports = manifest.get("reports")
    if not isinstance(reports, dict) or not reports:
        raise ValueError("reporting manifest must contain reports")
    base = Path(root) if root is not None else None
    for name, entry in reports.items():
        if entry.get("status") not in VALID_STATUSES:
            raise ValueError(f"invalid reporting status for {name}")
        if entry["status"] == "available":
            paths = [entry.get(key) for key in ("path", "json", "npz", "figure") if entry.get(key)]
            if base is not None and any(not (base / path).is_file() for path in paths):
                raise ValueError(f"available report has missing artifact: {name}")
        elif not entry.get("reason"):
            raise ValueError(f"non-available report requires a reason: {name}")


def build_reporting_manifest(run_id: str, reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    manifest = {
        "schema_version": REPORTING_MANIFEST_VERSION,
        "run_id": run_id,
        "status": "complete",
        "reports": reports,
    }
    validate_reporting_manifest(manifest)
    return manifest


def write_reporting_manifest(
    path: str | Path, manifest: dict[str, Any], root: str | Path | None = None
) -> None:
    """Write the manifest, optionally verifying every claimed artifact exists."""
    validate_reporting_manifest(manifest, root=root)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(target)
