import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from prototrim2.diagnostics.spatial import (
    noise_feature_rejection,
    normalized_mutual_information,
    purity,
    semantic_specialization,
)
from prototrim2.diagnostics.spatial_v4_clean_witness import clean_spatial_diagnostics
from prototrim2.records import records_from_payload

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "references" / "spatial"


def assert_same(actual, expected, path="root"):
    """Exact structure/discrete comparisons; small tolerance for real numbers."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            assert_same(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_same(a, e, f"{path}[{i}]")
    elif expected is None or isinstance(expected, (str, bool)):
        assert actual == expected, path
    elif isinstance(expected, (int, float)):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), path
        if isinstance(expected, float) and math.isnan(expected):
            assert math.isnan(actual), path
        else:
            assert actual == pytest.approx(expected, abs=1e-8, rel=1e-8), path
    else:
        assert actual == expected, path


@pytest.fixture(scope="module")
def frozen():
    records_payload = json.loads((REF / "example_records.json").read_text())
    metrics_payload = json.loads((REF / "metrics.json").read_text())
    return records_from_payload(records_payload), metrics_payload["dataset_diagnostics"]


def test_nmi_and_purity_by_hand():
    """Perfect classification has NMI=purity=1, invariant to slot renaming."""
    perfect = np.array([[5, 0], [0, 5]], dtype=np.int64)
    assert normalized_mutual_information(perfect) == pytest.approx(1.0)
    assert normalized_mutual_information(perfect[::-1, :]) == pytest.approx(1.0)
    assert purity(perfect) == pytest.approx(1.0)
    assert normalized_mutual_information(np.array([[5, 5], [0, 0]])) is None


def test_noise_feature_rejection_by_hand():
    """Average retained fraction among specified nuisance features only."""
    def role(hard):
        return SimpleNamespace(feature_active=True, feature_hard=np.array(hard, dtype=bool))

    records = SimpleNamespace(
        examples=[SimpleNamespace(instance=role([1, 0, 1, 0])),
                  SimpleNamespace(instance=role([0, 0, 1, 1]))],
        prototypes=[],
    )
    result = noise_feature_rejection(records, (1, 3), "instance")
    assert result["status"] == "available"
    assert result["num_noise_features"] == 2
    assert result["noise_retention"]["value"] == pytest.approx(0.25)
    assert result["noise_rejection"] == pytest.approx(0.75)


def test_semantic_specialization_matches_archive(frozen):
    """Recompute classwise archetype contingency, NMI and purity from records."""
    records, expected = frozen
    labels = {example.graph_id: str(example.metadata["niche"])
              for example in records.examples}
    actual = semantic_specialization(records, labels)
    assert_same(actual, expected["semantic_specialization"])


def test_noise_diagnostic_matches_archive(frozen):
    """Clean v4 does not declare a separate nuisance/noise-gene index set."""
    records, expected = frozen
    for role in ("instance", "prototype"):
        actual = noise_feature_rejection(records, None, role)
        assert_same(actual, expected["noise_feature_rejection"][role])


def test_clean_spatial_witness_and_gene_metrics_match_archive(frozen, monkeypatch):
    """Recompute full structural witness, background, and gene diagnostics.

    This regenerates the verified dataset but does not run the model or train.
    """
    from prototrim2.config import load_config
    from prototrim2.datasets import load_dataset

    monkeypatch.chdir(ROOT)  # Match frozen relative-path semantics.
    records, expected = frozen
    bundle = load_dataset(load_config(REF / "config.yaml"))
    actual = clean_spatial_diagnostics(records, bundle, random_repeats=128)
    # Convert any integer mapping keys into the JSON representation.
    actual = json.loads(json.dumps(actual))
    assert_same(actual, expected["clean_relation_recovery"])
