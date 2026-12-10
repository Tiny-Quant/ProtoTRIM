"""The one reporting implementation shared by ``prototrim2 train`` and ``prototrim2 report``.

``write_run_reporting`` writes the complete reporting set for one run directory:

* ``figures/training.png``, ``figures/stage_panel.png``, ``figures/prototypes/gallery.png``
  (from recorded history and stage panels; nothing is fabricated);
* ``figures/example_*.png`` plus ``extras/examples/*`` (best and worst recovery per
  class, and per archetype for Clean Spatial v4 when ground truth exists; coverage
  selection otherwise);
* ``figures/gt_overlay.png`` (datasets with ground truth), ``figures/gene_selection.png``
  and ``figures/slide_overview.png`` (Clean Spatial v4), ``figures/comparison.png``;
* ``extras/evidence_selection.json``, ``extras/comparison.json``;
* ``extras/reporting_manifest.json`` with per-artifact status, reporting source and
  code provenance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..provenance import source_identity, tracked_source_sha256
from ..records import RunRecords
from .baseline_figures import render_run_figures
from .evidence import (
    SPATIAL_DATASET,
    best_worst_plan,
    instance_rows,
    render_comparison,
    render_gene_selection,
    render_gt_overlay,
    summarize_cells,
)
from .export import export_reporting_artifacts
from .manifest import build_reporting_manifest, write_reporting_manifest

REPORTING_SCHEMA = "prototrim2.reporting.run.v1"
REPORTING_SOURCES = ("train", "checkpoint_regen")


def _json_write(path: Path, payload: Any) -> None:
    import json

    from ..outputs import json_safe

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, default=str), encoding="utf-8")


def _unavailable(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "path": None, "reason": reason}


def write_run_reporting(
    root: str | Path,
    *,
    run_id: str,
    dataset_name: str,
    model: Any,
    test_candidates: list[Any],
    bank: Any,
    bundle: Any,
    records: RunRecords,
    stage_id: str,
    checkpoint_epoch: int,
    niches: tuple[str, ...] | None,
    slide: dict[str, Any] | None,
    reporting_source: str,
    clean_spatial: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if reporting_source not in REPORTING_SOURCES:
        raise ValueError(f"unknown reporting source: {reporting_source}")
    root = Path(root)
    (root / "figures" / "prototypes").mkdir(parents=True, exist_ok=True)
    (root / "extras" / "examples").mkdir(parents=True, exist_ok=True)
    has_truth = bool(bundle.truth)
    spatial = dataset_name == SPATIAL_DATASET

    plan = None
    evidence_rows: list[dict[str, Any]] = []
    if has_truth:
        evidence_rows = instance_rows(records, bundle)
        plan = best_worst_plan(evidence_rows, group_by_archetype=spatial)

    manifest = export_reporting_artifacts(
        root,
        model,
        test_candidates,
        dataset_name=dataset_name,
        bank=bank,
        stage_id=stage_id,
        checkpoint_epoch=checkpoint_epoch,
        split_name="test",
        run_id=run_id,
        truth_provider=bundle.truth_provider(),
        coordinates=bundle.coordinates or None,
        example_metadata=bundle.example_metadata or None,
        node_domains=bundle.node_domains or None,
        niches=niches,
        slide=slide,
        run_records=records,
        dataset_metadata=bundle.metadata,
        selection_plan=plan,
    )
    reports = dict(manifest["reports"])
    reports.update(render_run_figures(root))

    if plan is not None:
        _json_write(root / "extras" / "evidence_selection.json", {
            **plan,
            "run_id": run_id,
            "dataset": dataset_name,
            "by_class": summarize_cells(evidence_rows, group_by_archetype=spatial),
        })
        reports["evidence_selection"] = {
            "status": "available", "path": "extras/evidence_selection.json", "reason": None,
        }
        reports["gt_overlay"] = render_gt_overlay(root, plan["entries"], dataset_name)
    else:
        reports["evidence_selection"] = _unavailable(
            f"{dataset_name} has no structural ground truth; coverage selection used"
        )
        reports["gt_overlay"] = _unavailable(
            f"{dataset_name} has no structural ground truth (retention-only reporting)"
        )

    selected = _selected_graph_ids(root)
    reports["comparison"] = render_comparison(root, records, bundle, selected)

    if spatial:
        from ..diagnostics.spatial_witness import clean_spatial_diagnostics

        clean = (
            clean_spatial
            if clean_spatial is not None
            else clean_spatial_diagnostics(records, bundle)
        )
        _json_write(root / "extras" / "spatial_clean_diagnostics.json", clean)
        reports["gene_selection"] = render_gene_selection(root, clean)
    else:
        reports["gene_selection"] = _unavailable(
            f"{dataset_name} has no gene-level ground truth"
        )

    if "spatial_overview_figure" not in reports:
        reports["spatial_overview_figure"] = _unavailable(
            f"{dataset_name} does not supply whole-slide coordinates"
        )

    provenance = source_identity()
    manifest = build_reporting_manifest(run_id, reports)
    manifest.update({
        "schema": REPORTING_SCHEMA,
        "reporting_source": reporting_source,
        "dataset": dataset_name,
        "stage_evaluated": stage_id,
        "checkpoint_epoch": int(checkpoint_epoch),
        "code": {
            "tracked_source_sha256": tracked_source_sha256(),
            "base_commit": provenance.get("base_commit"),
            "dirty_tracked_source": provenance.get("dirty_tracked_source"),
        },
    })
    write_reporting_manifest(root / "extras" / "reporting_manifest.json", manifest, root=root)
    return manifest


def _selected_graph_ids(root: Path) -> list[str]:
    import json

    path = root / "extras" / "examples" / "selection.json"
    if not path.is_file():
        return []
    selections = json.loads(path.read_text(encoding="utf-8")).get("selections", [])
    seen: list[str] = []
    for item in selections:
        graph_id = str(item["graph_id"])
        if graph_id not in seen:
            seen.append(graph_id)
    return seen
