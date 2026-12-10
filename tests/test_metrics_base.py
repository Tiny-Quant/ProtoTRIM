"""Unit tests for the shared metric primitives (no model, no dataset)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from prototrim2.metrics.base import binary_auprc, binary_auroc, macro_mean, role_units

TRUTH = [True, False, True, False]
PERFECT = [0.9, 0.1, 0.8, 0.2]
REVERSED = [0.1, 0.9, 0.2, 0.8]


def test_binary_auroc_is_undefined_for_empty_or_single_class_truth():
    assert binary_auroc([], []) is None
    assert binary_auroc([True, True], [0.1, 0.9]) is None
    assert binary_auroc([False, False], [0.1, 0.9]) is None
    assert binary_auroc(TRUTH, PERFECT[:2]) is None


def test_binary_auroc_ranks_scores():
    assert binary_auroc(TRUTH, PERFECT) == pytest.approx(1.0)
    assert binary_auroc(TRUTH, REVERSED) == pytest.approx(0.0)
    assert binary_auroc(TRUTH, [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


def test_binary_auprc_is_undefined_for_empty_or_single_class_truth():
    assert binary_auprc([], []) is None
    assert binary_auprc([True, True], [0.1, 0.9]) is None
    assert binary_auprc([False, False], [0.1, 0.9]) is None


def test_binary_auprc_prefers_positive_ranked_first():
    assert binary_auprc(TRUTH, PERFECT) == pytest.approx(1.0)
    assert binary_auprc(TRUTH, REVERSED) < binary_auprc(TRUTH, PERFECT)


def test_macro_mean_excludes_undefined_entries():
    result = macro_mean([1.0, None, float("nan"), 3.0])
    assert result.value == pytest.approx(2.0)
    assert (result.n, result.n_defined, result.n_undefined) == (4, 2, 2)
    assert macro_mean([None, float("nan")]).value is None


def test_role_units_selects_instance_and_prototype_rationales():
    records = SimpleNamespace(
        examples=[SimpleNamespace(instance="i0"), SimpleNamespace(instance="i1")],
        prototypes=[SimpleNamespace(rationale="p0")],
    )
    assert role_units(records, "instance") == ["i0", "i1"]
    assert role_units(records, "prototype") == ["p0"]
    with pytest.raises(ValueError):
        role_units(records, "unknown")
