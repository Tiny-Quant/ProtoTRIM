import numpy as np
import pytest
from torch_geometric.data import Data

from prototrim2.model.selection import (
    GraphCandidate,
    PrototypeSelector,
    bank_to_json,
    restore_bank,
    select_fixed_random,
    select_kmedoids,
    select_kmedoids_bank,
)


def candidates():
    """Four eligible graphs per class; IDs are stable and class-major."""
    return [
        GraphCandidate(graph_id=f"{name}{j}", label=c, data=Data())
        for c, name in enumerate(("a", "b"))
        for j in range(4)
    ]


def distance_matrix():
    """Within each class, the candidates lie at positions 0, 1, 10, 11."""
    positions = np.array([0, 1, 10, 11, 0, 1, 10, 11], dtype=float)
    d = np.abs(positions[:, None] - positions[None, :])
    d[:4, 4:] = d[4:, :4] = 0.0  # Cross-class distances must be ignored.
    return d


def test_random_selection_is_seeded_class_matched_and_unique():
    pool = candidates()
    kwargs = dict(num_classes=2, k_per_class=2, seed=17)
    bank = select_fixed_random(pool, **kwargs)
    reordered = select_fixed_random(list(reversed(pool)), **kwargs)

    assert bank.parent_ids == reordered.parent_ids
    assert len(bank.slots) == 4
    assert bank.slot_classes == (0, 0, 1, 1)
    assert len(set(bank.parent_ids)) == 4
    assert all(slot.parent_id in {c.graph_id for c in pool if c.label == slot.class_index}
               for slot in bank.slots)
    assert all(slot.parent is next(c.data for c in pool if c.graph_id == slot.parent_id)
               for slot in bank.slots)


def test_random_selection_enforces_training_membership():
    pool = candidates()
    with pytest.raises(ValueError, match="training examples"):
        select_fixed_random(
            pool,
            num_classes=2,
            k_per_class=2,
            seed=17,
            training_ids={candidate.graph_id for candidate in pool[:-1]},
        )


def test_kmedoids_recovers_hand_computed_optimum_per_class():
    """For points 0,1,10,11 and k=2, medoids 1 and 10 give cost 2."""
    pool = candidates()
    result = select_kmedoids(
        [item.graph_id for item in pool],
        [item.label for item in pool],
        distance_matrix(),
        k=2,
    )

    assert result.medoid_ids == {0: ("a1", "a2"), 1: ("b1", "b2")}
    for c, prefix in ((0, "a"), (1, "b")):
        info = result.class_metadata[c]
        assert info["objective"] == pytest.approx(2.0)
        assert info["assignments"] == {
            f"{prefix}0": f"{prefix}1",
            f"{prefix}1": f"{prefix}1",
            f"{prefix}2": f"{prefix}2",
            f"{prefix}3": f"{prefix}2",
        }
        assert info["termination_reason"] == "one_swap_local_optimum"


def test_kmedoids_is_a_one_swap_local_optimum():
    pool = candidates()
    d = distance_matrix()
    result = select_kmedoids(
        [item.graph_id for item in pool], [item.label for item in pool], d, k=2
    )
    for cls in (0, 1):
        idx = [i for i, item in enumerate(pool) if item.label == cls]
        ids = [pool[i].graph_id for i in idx]
        within = d[np.ix_(idx, idx)]
        medoids = [ids.index(pid) for pid in result.medoid_ids[cls]]
        objective = lambda chosen: float(within[:, chosen].min(axis=1).sum())
        for removed in medoids:
            for added in set(range(len(ids))) - set(medoids):
                proposed = [added if j == removed else j for j in medoids]
                assert objective(proposed) >= objective(medoids) - 1e-12


def test_kmedoids_is_independent_of_candidate_input_order():
    pool = candidates()
    reverse = list(reversed(range(len(pool))))
    d = distance_matrix()
    original = select_kmedoids(
        [c.graph_id for c in pool], [c.label for c in pool], d, k=2
    )
    permuted = select_kmedoids(
        [pool[i].graph_id for i in reverse],
        [pool[i].label for i in reverse],
        d[np.ix_(reverse, reverse)],
        k=2,
    )
    assert original.medoid_ids == permuted.medoid_ids


def test_kmedoids_rejects_asymmetric_distances():
    pool = candidates()
    d = distance_matrix()
    d[0, 1] += 0.2
    with pytest.raises(ValueError, match="symmetric"):
        select_kmedoids(
            [c.graph_id for c in pool], [c.label for c in pool], d, k=2
        )


def test_kmedoids_bank_contains_original_training_graphs():
    pool = candidates()
    bank = select_kmedoids_bank(
        pool, num_classes=2, k_per_class=2, distances=distance_matrix()
    )
    assert bank.parent_ids == ("a1", "a2", "b1", "b2")
    assert bank.algorithm == "kmedoids"
    assert all(slot.parent is next(c.data for c in pool if c.graph_id == slot.parent_id)
               for slot in bank.slots)


def test_encoded_refresh_occurs_once_after_best_checkpoint():
    pool = candidates()
    selector = PrototypeSelector(
        num_classes=2,
        k_per_class=2,
        strategy="encoded",
        seed=17,
        refresh_after_best=("ff",),
    )
    initial = selector.initialize(pool)
    assert initial.algorithm == "random"
    assert selector.should_refresh_after_best("ff")
    assert not selector.should_refresh_after_best("mf")

    refreshed = selector.refresh_after_best(
        stage_id="ff", epoch=9, bank=initial,
        candidates=pool, distances=distance_matrix(),
    )
    assert refreshed.parent_ids == ("a1", "a2", "b1", "b2")
    assert refreshed.algorithm == "kmedoids"
    assert not selector.should_refresh_after_best("ff")
    assert len(refreshed.history) == len(initial.history) + len(refreshed.slots)
    assert all(event["refresh_trigger"] == "after_best_checkpoint"
               for event in refreshed.history[len(initial.history):])
    with pytest.raises(ValueError, match="unfired"):
        selector.refresh_after_best(
            stage_id="ff", epoch=10, bank=refreshed,
            candidates=pool, distances=distance_matrix(),
        )


def test_bank_roundtrip_preserves_slot_identities_and_history():
    pool = candidates()
    bank = select_fixed_random(pool, num_classes=2, k_per_class=2, seed=17)
    restored = restore_bank(pool, bank_to_json(bank))
    assert restored.parent_ids == bank.parent_ids
    assert restored.slot_classes == bank.slot_classes
    assert [s.slot_id for s in restored.slots] == [s.slot_id for s in bank.slots]
    assert restored.history == bank.history
    assert all(a.parent is b.parent for a, b in zip(restored.slots, bank.slots))
