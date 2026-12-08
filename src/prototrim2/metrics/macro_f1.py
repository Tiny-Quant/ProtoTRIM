"""Transparent macro-F1 audit (additive; legacy fields are not changed).

Per class ``c``, with pooled counts ``TP_c, FP_c, FN_c`` and support ``n_c``:

    F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c)

F1_c is undefined only when the denominator is zero, which means the class has
neither support nor any positive prediction. A class with support and zero true
positives has F1_c = 0 and is defined.

Reported aggregates:

* ``macro_f1_defined_only``: mean over defined classes.
* ``macro_f1_zero_inclusive``: mean over all classes with support, undefined
  values counted as 0. Only classes with ``n_c > 0`` enter.
* ``class_missed``: classes with support > 0 and TP = 0. A non-empty list raises
  ``warning``, so a missed class cannot appear as an excellent overall F1 without
  notice.

The legacy per-example ``hard_f1`` (``evaluation.py``) excludes NaN values, so a
class whose hard prediction is empty is dropped rather than scored 0. This module
exists to make that exclusion visible; it does not replace the legacy field.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def confusion_f1(
    true_positive: float, false_positive: float, false_negative: float
) -> float | None:
    """``2TP / (2TP + FP + FN)``, or ``None`` when the denominator is zero."""
    denominator = 2.0 * true_positive + false_positive + false_negative
    if denominator <= 0:
        return None
    return float(2.0 * true_positive / denominator)


def macro_f1_block(per_class: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Build the audit block from ``{class: {tp, fp, fn, support}}``."""
    classes: dict[str, dict[str, Any]] = {}
    defined: list[float] = []
    zero_inclusive: list[float] = []
    missed: list[str] = []
    for name in sorted(per_class):
        counts = per_class[name]
        tp = float(counts["tp"])
        fp = float(counts["fp"])
        fn = float(counts["fn"])
        support = float(counts["support"])
        f1 = confusion_f1(tp, fp, fn)
        if support <= 0 and f1 is None:
            status = "undefined_no_support_no_prediction"
        elif f1 is None:  # unreachable when support>0; kept explicit
            status = "undefined"
        else:
            status = "defined"
        if f1 is not None:
            defined.append(f1)
        if support > 0:
            zero_inclusive.append(f1 if f1 is not None else 0.0)
            if tp == 0:
                missed.append(name)
        classes[name] = {
            "f1": f1,
            "f1_status": status,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
        }
    n_undefined = len(classes) - len(defined)
    warning = None
    if missed:
        warning = (
            f"classes {missed} have support but zero true positives; "
            "the defined-only macro-F1 must not be read as recovery of these classes"
        )
    return {
        "per_class": classes,
        "n_classes": len(classes),
        "n_defined": len(defined),
        "n_undefined": n_undefined,
        "macro_f1_defined_only": float(sum(defined) / len(defined)) if defined else None,
        "macro_f1_zero_inclusive": (
            float(sum(zero_inclusive) / len(zero_inclusive)) if zero_inclusive else None
        ),
        "class_missed": missed,
        "warning": warning,
    }


def prediction_counts_from_confusion(confusion: list[list[int]]) -> dict[str, dict[str, float]]:
    """Per-class counts from a ``[true][predicted]`` confusion matrix."""
    size = len(confusion)
    counts: dict[str, dict[str, float]] = {}
    for c in range(size):
        tp = float(confusion[c][c])
        support = float(sum(confusion[c]))
        fp = float(sum(confusion[r][c] for r in range(size) if r != c))
        fn = support - tp
        counts[f"class_{c}"] = {"tp": tp, "fp": fp, "fn": fn, "support": support}
    return counts
