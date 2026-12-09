"""Assembly of ``summary.json`` v2: the single headline run report.

Every value here is **copied** from a canonical source — ``evaluation.json``,
``final_panel.json`` or ``extras/diagnostics.json``.  Nothing is recomputed
with a different formula, so the headline file can never disagree with the
detailed artifacts.  Per-example and per-slot arrays stay in ``extras/``.

The one structural change is naming.  ``evaluation.rationale_report`` puts two
different aggregations under a single ``overall`` key:

* nine **macro** means over per-example scores, and
* a nested ``pooled`` dict computed by concatenating every unique edge and
  scoring once.

Those answer different questions and must not be read as one number, so this
module surfaces them as explicit ``macro`` and ``pooled`` sections without
touching the evaluator.
"""

from __future__ import annotations

from typing import Any

SUMMARY_SCHEMA_VERSION = "prototrim2.six_step_v1.summary.v3"

_RATIONALE_SCALARS = (
    "edge_auroc",
    "edge_auprc",
    "hard_precision",
    "hard_recall",
    "hard_f1",
    "hard_jaccard",
    "rho_p",
    "rho_det",
    "anchor_preserved",
)


def _split_macro_pooled(section: dict[str, Any] | None) -> dict[str, Any]:
    """Separate the macro means from the pooled edge-level aggregate."""
    if not isinstance(section, dict):
        return {"macro": {}, "pooled": {}, "count": 0}
    macro = {key: section[key] for key in _RATIONALE_SCALARS if key in section}
    return {
        "macro": macro,
        "pooled": dict(section.get("pooled", {})),
        "count": section.get("count", 0),
    }


def _rationale_role(role_section: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(role_section, dict):
        return {"status": "unavailable", "reason": "not computed"}
    status = role_section.get("status")
    if status != "available":
        return {"status": status or "unavailable", "reason": role_section.get("reason")}
    payload = {"status": "available", **_split_macro_pooled(role_section.get("overall"))}
    payload["by_niche"] = {
        niche: _split_macro_pooled(value)
        for niche, value in (role_section.get("by_niche") or {}).items()
    }
    payload["target_isolated_rate"] = role_section.get("target_isolated_rate")
    payload["unreachable_edge_fraction"] = role_section.get("unreachable_edge_fraction")
    return payload


def _rationale_block(rationale: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(rationale, dict) or rationale.get("status") != "available":
        return {
            "status": (rationale or {}).get("status", "unavailable"),
            "reason": (rationale or {}).get("reason", "not computed"),
        }
    return {
        "status": "available",
        "state": rationale.get("state"),
        "instance": _rationale_role(rationale.get("instance")),
        "prototype": _rationale_role(rationale.get("prototype")),
    }


def _prototype_block(prototypes: dict[str, Any] | None) -> dict[str, Any]:
    """Headline prototype behaviour.

    ``used_slot_fraction`` is named explicitly rather than ``coverage``,
    because ``coverage`` already means reporting example coverage.
    """
    if not isinstance(prototypes, dict) or prototypes.get("status") != "available":
        return {
            "status": (prototypes or {}).get("status", "unavailable"),
            "reason": (prototypes or {}).get("reason", "not computed"),
        }
    slots = prototypes.get("slots") or []
    unused = prototypes.get("unused_slots") or []
    total = int(prototypes.get("num_slots", len(slots)))
    used = total - len(unused)
    specialization = prototypes.get("niche_specialization") or {}

    composition: dict[str, int] = {}
    for slot in slots:
        niche = slot.get("parent_niche")
        if niche is not None:
            composition[str(niche)] = composition.get(str(niche), 0) + 1

    return {
        "status": "available",
        "state": prototypes.get("state"),
        "num_slots": total,
        "used_slots": used,
        "unused_slots": len(unused),
        "unused_slot_ids": list(unused),
        "used_slot_fraction": (used / total) if total else float("nan"),
        "assignment_entropy": prototypes.get("assignment_entropy"),
        "effective_num_prototypes": prototypes.get("effective_num_prototypes"),
        "duplicate_parent_count": prototypes.get("duplicate_parent_count"),
        "mean_true_class_margin": prototypes.get("mean_true_class_margin"),
        "mean_true_class_similarity": prototypes.get("mean_true_class_similarity"),
        "mean_nearest_competing_similarity": prototypes.get("mean_nearest_competing_similarity"),
        "within_class_prototype_similarity": prototypes.get("within_class_prototype_similarity"),
        "prototype_rationale_overlap": prototypes.get("prototype_rationale_overlap"),
        "niche_nmi_overall": specialization.get("nmi_overall"),
        "niche_nmi_per_class": specialization.get("nmi_per_class"),
        "slot_purity": specialization.get("slot_purity"),
        "parent_niche_composition": composition or None,
    }


def _reporting_block(
    enabled: bool,
    coverage: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    block: dict[str, Any] = {"enabled": bool(enabled)}
    if coverage:
        block.update(
            {
                "requested_cells": coverage.get("requested_cells"),
                "populated_cells": coverage.get("populated_cells"),
                "missing_cells": coverage.get("missing_cells"),
                "representative_rule": coverage.get("representative_rule"),
                "axes": coverage.get("axes"),
                "cells": [
                    {
                        key: cell.get(key)
                        for key in (
                            "class",
                            "niche",
                            "correct",
                            "status",
                            "graph_id",
                            "candidates",
                        )
                    }
                    for cell in coverage.get("cells", [])
                ],
            }
        )
    if manifest:
        block["artifacts"] = {
            name: {
                "status": entry.get("status"),
                "path": entry.get("path") or entry.get("json"),
                "reason": entry.get("reason"),
            }
            for name, entry in (manifest.get("reports") or {}).items()
        }
    return block


def build_summary(
    *,
    run_id: str,
    run_kind: str,
    task: str,
    dataset_name: str,
    stages: list[str],
    wall_seconds: float,
    evaluation: dict[str, Any],
    final_panel: dict[str, Any],
    diagnostics: dict[str, Any],
    dataset_metadata: dict[str, Any],
    split: dict[str, list[str]],
    reporting_enabled: bool,
    coverage: dict[str, Any] | None = None,
    reporting_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the headline report by copying canonical values."""
    rationale = diagnostics.get("rationale")
    prototypes = diagnostics.get("prototypes")
    faithfulness = (
        rationale.get("faithfulness")
        if isinstance(rationale, dict) and rationale.get("status") == "available"
        else {"status": "unavailable", "reason": "rationale report unavailable"}
    )
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        # Kept at the top level for existing consumers.
        "run_id": run_id,
        "status": "complete",
        "run": {
            "run_id": run_id,
            "status": "complete",
            "run_kind": run_kind,
            "task": task,
            "stages": list(stages),
            "wall_seconds": wall_seconds,
        },
        "dataset": {
            "name": dataset_name,
            "num_examples": dataset_metadata.get("num_examples"),
            "num_classes": dataset_metadata.get("num_classes"),
            "input_dim": dataset_metadata.get("input_dim"),
            "edge_dim": dataset_metadata.get("edge_dim"),
            "has_ground_truth": dataset_metadata.get("has_ground_truth"),
            "data_hash": (dataset_metadata.get("metadata") or {}).get("data_hash"),
            # The split payload now carries identity alongside membership.
            "split_sizes": split.get("counts")
            or {name: len(ids) for name, ids in split.items() if isinstance(ids, (list, tuple))},
            "split_id": split.get("split_id"),
        },
        "prediction": {"test": dict(evaluation)},
        "states": dict(final_panel),
        "rationale": _rationale_block(rationale),
        "faithfulness": faithfulness,
        "prototypes": _prototype_block(prototypes),
        "reporting": _reporting_block(reporting_enabled, coverage, reporting_manifest),
        "artifacts": {
            "diagnostics": "extras/diagnostics.json",
            "dataset": "dataset.json",
            "evaluation": "evaluation.json",
            "final_panel": "final_panel.json",
            "stage_panels": "stage_panels.json",
            "training_history": "training_history.json",
            "prototype_bank": "prototype_bank.json",
            "checkpoint": "checkpoint.pt",
        },
    }
