import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from prototrim2.model.selection import GraphCandidate
from prototrim2.model.selection_geometry import (
    DISTANCE_CACHE_VERSION,
    build_parent_distance_matrix,
    candidate_data_hash,
    tensor_state_hash,
)
from prototrim2.model.similarity import ComparisonView
from prototrim2.model.similarity import CosineSimilarity, SquaredEuclideanSimilarity


def candidate(name, label, *, x=1.0):
    return GraphCandidate(
        graph_id=name,
        label=label,
        data=Data(
            x=torch.tensor([[x]], dtype=torch.float64),
            edge_index=torch.empty((2, 0), dtype=torch.long),
        ),
    )


def view(nodes, *, masses=None, root=None):
    h = torch.tensor([nodes], dtype=torch.float64)
    if masses is None:
        masses = [1.0] * len(nodes)
    return ComparisonView(
        node_embeddings=h,
        node_validity=torch.ones(h.shape[:2], dtype=torch.bool),
        node_mass=torch.tensor([masses], dtype=torch.float64),
        root_index=None if root is None else torch.tensor([root], dtype=torch.long),
    )


def test_cosine_distance_class_blocks_and_sorted_candidates():
    # Input is intentionally unsorted; output follows sorted graph IDs a,b,c,d.
    candidates = [candidate("d", 1), candidate("b", 0),
                  candidate("a", 0), candidate("c", 1)]
    views = {
        "a": view([[1, 0]]),
        "b": view([[0, 1]]),
        "c": view([[1, 0]]),
        "d": view([[-1, 0]]),
    }
    result = build_parent_distance_matrix(
        candidates, views, similarity=CosineSimilarity(), task="graph_classification"
    )
    expected = np.array([
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 2],
        [0, 0, 2, 0],
    ], dtype=np.float64)
    np.testing.assert_allclose(result.distances, expected, atol=1e-12)
    assert result.class_metadata[0]["candidate_ids"] == ["a", "b"]
    assert result.class_metadata[1]["candidate_ids"] == ["c", "d"]


def test_squared_euclidean_uses_mass_weighted_graph_readout():
    candidates = [candidate("a", 0), candidate("b", 0)]
    views = {
        # Sum m_v h_v = 0.25*(0,0) + 0.75*(4,0) = (3,0)
        "a": view([[0, 0], [4, 0]], masses=[0.25, 0.75]),
        # Sum m_v h_v = (0,2)
        "b": view([[0, 2]], masses=[1.0]),
    }
    result = build_parent_distance_matrix(
        candidates, views, similarity=SquaredEuclideanSimilarity(),
        task="graph_classification",
    )
    # ||(3,0) - (0,2)||^2 = 9 + 4 = 13
    np.testing.assert_allclose(result.distances, [[0, 13], [13, 0]], atol=1e-12)


def test_node_classification_uses_target_node_not_pooling():
    candidates = [candidate("a", 0), candidate("b", 0)]
    views = {
        "a": view([[100, 100], [1, 0]], root=1),
        "b": view([[0, 1], [100, 100]], root=0),
    }
    result = build_parent_distance_matrix(
        candidates, views, similarity=CosineSimilarity(task="node_classification"),
        task="node_classification",
    )
    np.testing.assert_allclose(result.distances, [[0, 1], [1, 0]], atol=1e-12)


def test_zero_embeddings_produce_finite_distances_and_zero_diagonal():
    candidates = [candidate("a", 0), candidate("b", 0)]
    views = {"a": view([[0, 0]]), "b": view([[1, 0]])}
    result = build_parent_distance_matrix(
        candidates, views, similarity=CosineSimilarity(), task="graph_classification"
    )
    np.testing.assert_allclose(result.distances, [[0, 1], [1, 0]], atol=1e-12)
    assert np.isfinite(result.distances).all()


def test_generic_symmetric_geometry_evaluates_unique_pairs_only():
    class AbsoluteDistance:
        geometry = "custom_abs"
        symmetric = True

        def pair_distance(self, left, right):
            a = left.node_embeddings[0, 0, 0]
            b = right.node_embeddings[0, 0, 0]
            # Nonzero self-distance to test the forced-zero selection diagonal.
            return torch.abs(a - b) + (7.0 if bool(a == b) else 0.0)

    candidates = [candidate("a", 0), candidate("b", 0), candidate("c", 0)]
    views = {"a": view([[0]]), "b": view([[2]]), "c": view([[5]])}
    result = build_parent_distance_matrix(
        candidates, views, similarity=AbsoluteDistance(), task="graph_classification"
    )
    np.testing.assert_allclose(
        result.distances,
        [[0, 2, 5], [2, 0, 3], [5, 3, 0]],
        atol=1e-12,
    )
    meta = result.class_metadata[0]
    assert meta["pair_solves"] == 6  # 3 diagonal + 3 unordered pairs
    assert meta["raw_diagonal"] == [7.0, 7.0, 7.0]
    assert meta["unique_off_diagonal_solves"] == 3


def test_cache_hit_and_version_change_invalidate_cache(tmp_path, monkeypatch):
    import prototrim2.model.selection_geometry as geom

    candidates = [candidate("a", 0), candidate("b", 0)]
    views = {"a": view([[1, 0]]), "b": view([[0, 1]])}
    params = dict(
        candidates=candidates, views_by_id=views,
        similarity=CosineSimilarity(), task="graph_classification",
        cache_dir=tmp_path, cache_context={"context_encoder_state_hash": "weights-v1"},
    )
    first = build_parent_distance_matrix(**params)
    second = build_parent_distance_matrix(**params)
    assert (first.cache_metadata["cache_hits"], first.cache_metadata["cache_misses"]) == (0, 1)
    assert (second.cache_metadata["cache_hits"], second.cache_metadata["cache_misses"]) == (1, 0)
    np.testing.assert_array_equal(first.distances, second.distances)

    monkeypatch.setattr(geom, "DISTANCE_CACHE_VERSION", DISTANCE_CACHE_VERSION + "_test")
    third = build_parent_distance_matrix(**params)
    assert third.cache_metadata["cache_hits"] == 0
    assert third.cache_metadata["cache_misses"] == 1
    np.testing.assert_array_equal(first.distances, third.distances)
    assert first.class_metadata[0]["cache_key"] != third.class_metadata[0]["cache_key"]


def test_hashes_change_with_model_or_candidate_contents():
    layer = torch.nn.Linear(2, 2)
    before = tensor_state_hash(layer)
    with torch.no_grad():
        layer.weight[0, 0] += 0.25
    assert tensor_state_hash(layer) != before

    a = candidate("a", 0, x=1.0)
    changed = candidate("a", 0, x=2.0)
    assert candidate_data_hash(a) != candidate_data_hash(changed)
    assert candidate_data_hash(a) == candidate_data_hash(candidate("a", 0, x=1.0))


def test_missing_views_and_bad_pair_batch_size_are_rejected():
    candidates = [candidate("a", 0)]
    with pytest.raises(KeyError, match="missing full-context encodings"):
        build_parent_distance_matrix(
            candidates, {}, similarity=CosineSimilarity(), task="graph_classification"
        )
    with pytest.raises(ValueError, match="pair_batch_size"):
        build_parent_distance_matrix(
            candidates, {"a": view([[1, 0]])}, similarity=CosineSimilarity(),
            task="graph_classification", pair_batch_size=0,
        )
