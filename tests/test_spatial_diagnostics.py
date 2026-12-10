"""Unit tests for spatial diagnostic mathematics (no archived artifacts)."""

import numpy as np
import pytest
from types import SimpleNamespace

from prototrim2.diagnostics.spatial import normalized_mutual_information, noise_feature_rejection, purity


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
