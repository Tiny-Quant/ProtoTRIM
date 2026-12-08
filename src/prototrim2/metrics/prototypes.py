"""Prototype-structure headline metrics (Phase 2).

One headline **family** with three generic members, all computed within a
single atomic run because slot identity is run-specific:

``prototype_coverage``
    Does each prototype serve as the principal reference for at least some
    examples of its class?

``prototype_representation_diversity``
    Are the within-class prototypes different *as representations*?

``prototype_usage_balance``
    Is usage spread evenly across a class's prototypes, or does one dominate?

**Naming matters.** The normalized assignment entropy measures usage
*balance/evenness*, not semantic specialization: four prototypes used equally
on indistinguishable data score ``1.0``.  Semantic specialization requires an
external factor (e.g. the spatial simulator's niche subtype) and lives in the
dataset-specific diagnostics module, never here.

All three share one assignment rule, the dominant **true-class** prototype:

    k*_i = argmax_k A[i, y_i, k]

The true class is used because coverage asks whether the prototypes *of a
class* are each used by that class's examples; keying on the predicted class
would conflate coverage with prediction error.  Ties resolve to the lowest k.
"""

from __future__ import annotations

import math

import numpy as np

from .base import MetricValue, macro_mean, not_applicable


def assignments_by_class(records) -> dict[int, np.ndarray]:
    """``{class: array of k*_i}`` over examples whose TRUE label is that class."""
    grouped: dict[int, list[int]] = {}
    for example in records.examples:
        grouped.setdefault(int(example.true_label), []).append(int(example.assigned_slot))
    return {c: np.asarray(v, dtype=np.int64) for c, v in sorted(grouped.items())}


def usage_histogram(records) -> dict[int, np.ndarray]:
    """``{class: counts over the K slots of that class}``."""
    k = int(records.k_per_class)
    histograms: dict[int, np.ndarray] = {}
    for class_index, slots in assignments_by_class(records).items():
        counts = np.zeros(k, dtype=np.int64)
        for slot in slots:
            if 0 <= slot < k:
                counts[slot] += 1
        histograms[class_index] = counts
    return histograms


def prototype_coverage(records) -> MetricValue:
    """Fraction of each class's slots that win at least one own-class example.

        Coverage_c = |{k : exists i, y_i = c, k*_i = k}| / K

    Macro-averaged over classes present in the evaluated partition.  Counts
    argmax *wins*, never nonzero aggregation weights, so a slot with a small
    positive weight that never wins contributes 0.
    """
    k = int(records.k_per_class)
    if k < 1:
        return not_applicable("k_per_class must be >= 1")
    histograms = usage_histogram(records)
    if not histograms:
        return not_applicable("no evaluated examples")
    per_class: dict[str, float] = {}
    values: list[float | None] = []
    for class_index, counts in histograms.items():
        value = float((counts > 0).sum()) / float(k)
        per_class[f"class_{class_index}"] = value
        values.append(value)
    result = macro_mean(values, detail={"per_class": per_class, "k_per_class": k})
    return MetricValue(
        value=result.value, n=len(histograms), n_defined=result.n_defined,
        n_undefined=int(records.num_classes) - len(histograms),
        detail={**result.detail, "n_classes_present": len(histograms),
                "n_classes_total": int(records.num_classes)},
    )


def coverage_by_similarity(records) -> MetricValue:
    """Coverage computed from similarity rather than attribution (diagnostic).

    Under ``mean`` aggregation the two coincide, because the weight is a
    constant across k.  Under learned weights they can differ: a slot may be
    the most *similar* yet never win the attribution argmax.  Reporting both
    makes that difference visible without adding a headline metric.
    """
    k = int(records.k_per_class)
    if k < 1 or not records.examples:
        return not_applicable("no evaluated examples")
    grouped: dict[int, set[int]] = {}
    for example in records.examples:
        label = int(example.true_label)
        slot = int(np.argmax(example.similarities[label]))
        grouped.setdefault(label, set()).add(slot)
    values = [float(len(slots)) / float(k) for slots in grouped.values()]
    return macro_mean(values, detail={"k_per_class": k, "source": "similarity"})


def prototype_representation_diversity(records) -> MetricValue:
    """Within-class representation distinctness.

        D_c = 1 - (2 / (K(K-1))) * sum_{k<l} cos(z^P_ck, z^P_cl)

    ``D_c = 0`` for identical prototypes, ``1`` for orthogonal, ``2`` for
    antipodal.  Undefined for ``K = 1`` (no pairs).  Computed on the pooled
    prototype readouts of the evaluated forward, so masked prototypes are
    measured as the model actually uses them.
    """
    k = int(records.k_per_class)
    if k < 2:
        return not_applicable("representation diversity needs K >= 2", k_per_class=k)
    if not records.prototypes:
        return not_applicable("no prototype records")

    by_class: dict[int, list[np.ndarray]] = {}
    for prototype in records.prototypes:
        by_class.setdefault(int(prototype.class_index), []).append(
            np.asarray(prototype.readout, dtype=np.float64)
        )

    per_class: dict[str, float | None] = {}
    values: list[float | None] = []
    for class_index, readouts in sorted(by_class.items()):
        if len(readouts) < 2:
            per_class[f"class_{class_index}"] = None
            values.append(None)
            continue
        matrix = np.stack(readouts)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        unit = matrix / np.maximum(norms, 1e-12)
        gram = unit @ unit.T
        pairs = [
            float(gram[i, j]) for i in range(len(readouts)) for j in range(i + 1, len(readouts))
        ]
        value = 1.0 - (sum(pairs) / len(pairs))
        per_class[f"class_{class_index}"] = value
        values.append(value)
    return macro_mean(values, detail={"per_class": per_class, "k_per_class": k})


def prototype_usage_balance(records) -> MetricValue:
    """Evenness of within-class prototype usage (NOT semantic specialization).

        pi_ck = |{i : y_i = c, k*_i = k}| / N_c
        B_c   = -sum_k pi_ck log(pi_ck) / log K

    ``B_c = 0`` when one prototype absorbs the whole class; ``B_c = 1`` under
    perfectly even usage.  ``0 log 0 := 0``.  Undefined for ``K = 1`` (log K is
    zero) and for a class with no evaluated examples.

    High balance alone does **not** imply that prototypes capture different
    semantics; see ``diagnostics.spatial`` for a semantic measure.
    """
    k = int(records.k_per_class)
    if k < 2:
        return not_applicable("usage balance needs K >= 2", k_per_class=k)
    histograms = usage_histogram(records)
    if not histograms:
        return not_applicable("no evaluated examples")

    per_class: dict[str, float | None] = {}
    effective: dict[str, float | None] = {}
    values: list[float | None] = []
    for class_index, counts in histograms.items():
        total = int(counts.sum())
        if total == 0:
            per_class[f"class_{class_index}"] = None
            effective[f"class_{class_index}"] = None
            values.append(None)
            continue
        pi = counts.astype(np.float64) / float(total)
        entropy = -float(sum(p * math.log(p) for p in pi if p > 0.0))
        value = entropy / math.log(k)
        per_class[f"class_{class_index}"] = value
        effective[f"class_{class_index}"] = float(math.exp(entropy))
        values.append(value)
    return macro_mean(
        values,
        detail={
            "per_class": per_class,
            "effective_num_prototypes": effective,
            "k_per_class": k,
        },
    )


def unused_slots(records) -> list[str]:
    """Slot ids that never win an own-class example (diagnostic)."""
    histograms = usage_histogram(records)
    unused: list[str] = []
    for prototype in records.prototypes:
        counts = histograms.get(int(prototype.class_index))
        slot = int(prototype.slot_index)
        never_won = counts is None or (
            slot < counts.shape[0] and int(counts[slot]) == 0
        )
        if never_won:
            unused.append(prototype.slot_id)
    return unused
