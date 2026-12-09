"""Atomic run outputs and run identity for ProtoTRIM2 Phase 1."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from .config import ProtoTRIM2Config, config_to_dict


def _code_fingerprint() -> str:
    """Return a simple fingerprint of the prototrim2 source tree."""
    import os

    here = Path(__file__).resolve().parent
    hasher = hashlib.sha256()
    for root, _, files in os.walk(here):
        for name in sorted(files):
            if name.endswith(".py"):
                path = Path(root) / name
                hasher.update(path.read_bytes())
    return hasher.hexdigest()[:16]


def run_id(config: ProtoTRIM2Config, split: dict[str, Any] | None = None) -> str:
    """Stable run identity from resolved config + split + source fingerprint."""
    payload = json.dumps(config_to_dict(config), sort_keys=True, default=str)
    if split is not None:
        payload += json.dumps(split, sort_keys=True, default=str)
    payload += _code_fingerprint()
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def write_yaml_atomic(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


def json_safe(value: Any) -> Any:
    """Replace non-finite floats with None so undefined metrics are ``null``.

    Undefined (NaN/inf) is never serialized as a number; consumers distinguish
    it from zero via ``null``. Structure and key names are unchanged.
    """
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json_atomic(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_safe(value), indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def write_checkpoint_atomic(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


class ProtoTRIM2Run:
    """Atomic single-run directory manager for ProtoTRIM2 Phase 2.

    One atomic run represents exactly one train/validation/test experiment.
    The run is created in an ``*.incomplete`` directory, populated with all
    required artifacts, validated, and then atomically renamed to its final
    run-id directory.
    """

    # Artifacts that must exist before finalize() is called.
    # run_manifest.json and summary.json are written by finalize() itself.
    REQUIRED_BEFORE_FINALIZE = (
        "config.yaml",
        "checkpoint.pt",
        "prototype_bank.json",
        "training_history.json",
        "evaluation.json",
        "split_ids.json",
        "stage_panels.json",
        "final_panel.json",
        "mask_summary.json",
        "dataset.json",
        "metrics.json",
        "extras/diagnostics.json",
        "extras/example_records.json",
        "extras/selection_geometry.json",
        "extras/architecture_events.json",
        "extras/timing.json",
    )

    def __init__(
        self,
        root: Path,
        dataset: str,
        run_id: str,
        reporting_enabled: bool = False,
        a0_diagnostics_enabled: bool = False,
    ) -> None:
        self.root = Path(root)
        self.dataset = dataset
        self.run_id = run_id
        self.reporting_enabled = bool(reporting_enabled)
        self.a0_diagnostics_enabled = bool(a0_diagnostics_enabled)
        self.incomplete_dir = self.root / dataset / f"{run_id}.incomplete"
        self.final_dir = self.root / dataset / run_id

    def create(self) -> Path:
        if self.final_dir.exists():
            raise FileExistsError(f"run already exists: {self.final_dir}")
        self.incomplete_dir.mkdir(parents=True, exist_ok=True)
        if self.reporting_enabled:
            (self.incomplete_dir / "extras" / "examples").mkdir(parents=True, exist_ok=True)
            (self.incomplete_dir / "figures").mkdir(parents=True, exist_ok=True)
        return self.incomplete_dir

    def write_config(self, config: ProtoTRIM2Config) -> None:
        write_yaml_atomic(self.incomplete_dir / "config.yaml", config_to_dict(config))

    def write_checkpoint(self, state: dict[str, Any]) -> None:
        write_checkpoint_atomic(self.incomplete_dir / "checkpoint.pt", state)

    def write_bank(self, bank: dict[str, Any]) -> None:
        write_json_atomic(self.incomplete_dir / "prototype_bank.json", bank)

    def write_history(self, history: list[dict[str, Any]]) -> None:
        write_json_atomic(self.incomplete_dir / "training_history.json", history)

    def write_evaluation(self, evaluation: dict[str, Any]) -> None:
        write_json_atomic(self.incomplete_dir / "evaluation.json", evaluation)

    def write_split_ids(self, split_ids: dict[str, Any]) -> None:
        write_json_atomic(self.incomplete_dir / "split_ids.json", split_ids)

    def write_stage_panels(self, panels: dict[str, Any]) -> None:
        write_json_atomic(self.incomplete_dir / "stage_panels.json", panels)

    def write_final_panel(self, panel: dict[str, Any]) -> None:
        write_json_atomic(self.incomplete_dir / "final_panel.json", panel)

    def write_mask_summary(self, summary: dict[str, Any]) -> None:
        write_json_atomic(self.incomplete_dir / "mask_summary.json", summary)

    def write_dataset_metadata(self, metadata: dict[str, Any]) -> None:
        write_json_atomic(self.incomplete_dir / "dataset.json", metadata)

    def write_metrics(self, metrics: dict[str, Any]) -> None:
        """Run-level headline metrics, generic and dataset-specific diagnostics."""
        write_json_atomic(self.incomplete_dir / "metrics.json", metrics)

    def write_example_records(self, records: dict[str, Any]) -> None:
        """Canonical per-example/per-prototype evaluation records."""
        extras = self.incomplete_dir / "extras"
        extras.mkdir(parents=True, exist_ok=True)
        write_json_atomic(extras / "example_records.json", records)

    def write_diagnostics(self, diagnostics: dict[str, Any]) -> None:
        """Detailed rationale/prototype arrays belong under ``extras/``."""
        extras = self.incomplete_dir / "extras"
        extras.mkdir(parents=True, exist_ok=True)
        write_json_atomic(extras / "diagnostics.json", diagnostics)

    def write_selection_geometry(self, metadata: dict[str, Any]) -> None:
        extras = self.incomplete_dir / "extras"
        extras.mkdir(parents=True, exist_ok=True)
        write_json_atomic(extras / "selection_geometry.json", metadata)

    def write_architecture_events(self, events: list[dict[str, Any]]) -> None:
        extras = self.incomplete_dir / "extras"
        extras.mkdir(parents=True, exist_ok=True)
        write_json_atomic(extras / "architecture_events.json", events)

    def write_timing(self, timing: dict[str, Any]) -> None:
        extras = self.incomplete_dir / "extras"
        extras.mkdir(parents=True, exist_ok=True)
        write_json_atomic(extras / "timing.json", timing)

    def write_a0_diagnostics(
        self, mask_health: dict[str, Any], training_stability: dict[str, Any]
    ) -> None:
        extras = self.incomplete_dir / "extras"
        extras.mkdir(parents=True, exist_ok=True)
        write_json_atomic(extras / "a0_mask_health.json", mask_health)
        write_json_atomic(extras / "a0_training_stability.json", training_stability)

    def write_reporting_manifest(self, manifest: dict[str, Any]) -> None:
        write_json_atomic(self.incomplete_dir / "extras" / "reporting_manifest.json", manifest)

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        write_json_atomic(self.incomplete_dir / "run_manifest.json", manifest)

    def write_summary(self, summary: dict[str, Any]) -> None:
        write_json_atomic(self.incomplete_dir / "summary.json", summary)

    def _validate_artifacts(self) -> None:
        missing = [
            name
            for name in self.REQUIRED_BEFORE_FINALIZE
            if not (self.incomplete_dir / name).exists()
        ]
        if self.reporting_enabled:
            missing.extend(
                name
                for name in (
                    "extras/examples/selection.json",
                    "extras/reporting_manifest.json",
                )
                if not (self.incomplete_dir / name).exists()
            )
        if self.a0_diagnostics_enabled:
            missing.extend(
                name
                for name in (
                    "extras/a0_mask_health.json",
                    "extras/a0_training_stability.json",
                )
                if not (self.incomplete_dir / name).exists()
            )
        if missing:
            raise RuntimeError(f"cannot finalize run: missing {', '.join(missing)}")

    def _validate_semantic_versions(
        self, manifest: dict[str, Any], summary: dict[str, Any]
    ) -> None:
        required = {
            "model_family": "prototrim2",
            "model_semantics_version": "six_step_v1",
            "config_schema_version": 3,
            "artifact_schema_version": "six_step_v1.atomic.v1",
        }
        config_payload = yaml.safe_load(
            (self.incomplete_dir / "config.yaml").read_text(encoding="utf-8")
        )
        model_payload = config_payload.get("model", {})
        if config_payload.get("schema_version") != required["config_schema_version"]:
            raise RuntimeError("resolved config is not schema_version 3")
        if model_payload.get("semantics_version") != required["model_semantics_version"]:
            raise RuntimeError("resolved config is not six_step_v1")
        run_purpose = config_payload.get("run", {}).get("purpose")
        if not isinstance(run_purpose, str) or not run_purpose:
            raise RuntimeError("resolved config must declare run.purpose")
        if manifest.get("run_purpose") != run_purpose or summary.get("run_purpose") != run_purpose:
            raise RuntimeError("run purpose differs between config, manifest, and summary")
        for name, value in required.items():
            if manifest.get(name) != value:
                raise RuntimeError(f"run manifest must contain {name}={value!r}")
            if summary.get(name) != value:
                raise RuntimeError(f"run summary must contain {name}={value!r}")

    def finalize(self, manifest: dict[str, Any], summary: dict[str, Any]) -> Path:
        """Validate required artifacts and atomically commit the run."""
        self._validate_artifacts()
        self._validate_semantic_versions(manifest, summary)
        self.write_manifest(manifest)
        self.write_summary(summary)
        self.incomplete_dir.rename(self.final_dir)
        return self.final_dir

    def record_failure(self, message: str) -> None:
        failure_path = self.incomplete_dir.with_suffix(".failure")
        failure_path.write_text(
            json.dumps({"run_id": self.run_id, "message": message, "time": time.time()}),
            encoding="utf-8",
        )
        if self.incomplete_dir.exists():
            shutil.move(str(self.incomplete_dir), str(self.incomplete_dir) + ".diagnostics")
