from itertools import combinations

import numpy as np
import pytest

from src.belief import CORRECT, ONE_AWAY, WRONG, Belief, Space, feedback, get_space, n_partitions


@pytest.fixture(scope="module")
def space16():
    return get_space(16)


@pytest.fixture(scope="module")
def space8():
    return Space(8, cache=False)


def random_truth(rng, n=16):
    perm = rng.permutation(n)
    return [tuple(sorted(int(x) for x in perm[i:i + 4])) for i in range(0, n, 4)]


def truth_ids(space, truth):
    return [space.sid[g] for g in truth]


def test_partition_counts(space16, space8):
    assert len(space16.partitions) == 2_627_625 == n_partitions(16)
    assert len(space8.partitions) == 35
    # every partition covers each word exactly once
    cover = space16.members[space16.partitions[::9973]].reshape(-1, 16)
    assert (np.sort(cover, 1) == np.arange(16)).all()


def test_intersections(space16):
    s = space16
    for a, b in [(0, 0), (0, 1), (5, 1700), (1819, 3)]:
        assert s.inter[a, b] == len(set(s.subsets[a]) & set(s.subsets[b]))


def test_mass_sums_to_one(space16):
    rng = np.random.default_rng(1)
    b = Belief(space16, rng.uniform(0.001, 0.9, 1820))
    assert b.weights.sum() == pytest.approx(1.0)
    assert b.marginals().sum() == pytest.approx(4.0)
    b.update(17, WRONG)
    assert b.weights.sum() == pytest.approx(1.0)
    assert sum(b.outcome_probs(400).values()) == pytest.approx(1.0)


def test_true_partition_never_eliminated(space16):
    """Synthetic games with honest feedback: the truth always survives, mass stays 1."""
    rng = np.random.default_rng(0)
    for _ in range(25):
        truth = random_truth(rng)
        tids = truth_ids(space16, truth)
        probs = rng.uniform(0.0005, 0.3, 1820)
        probs[tids] = rng.uniform(0.01, 0.9, 4)
        b = Belief(space16, probs)
        solved = set()
        for _turn in range(10):
            avail = [i for i, s in enumerate(space16.subsets) if not (set(s) & solved)]
            # mix of random and MAP guesses so all outcome types occur
            m = b.marginals()
            g = int(rng.choice(avail)) if rng.random() < 0.5 else int(max(avail, key=lambda i: m[i]))
            fb = feedback(space16.subsets[g], truth)
            b.update(g, fb)
            assert b.prob_of(tids) > 0
            assert b.weights.sum() == pytest.approx(1.0)
            if fb == CORRECT:
                solved |= set(space16.subsets[g])
            if len(solved) == 16:
                break


def test_correct_update_shrinks(space16):
    rng = np.random.default_rng(3)
    truth = random_truth(rng)
    b = Belief(space16)
    expected = [5775, 35, 1]  # partitions of the remaining 12, 8, 4 words
    for g, n in zip(truth, expected):
        b.update(space16.sid[g], CORRECT)
        assert len(b) == n
        assert b.marginals()[space16.sid[g]] == pytest.approx(1.0)


def test_toy_8_hand_worked(space8):
    """8 words, 2 groups. Guess g={0,1,2,3}; overlaps with the other group are 4-k.

    Hand count (35 partitions): correct k=4 -> 1; one away k in {3,1} -> 4*4 = 16;
    wrong k=2 -> C(4,2)*C(4,2)/2 = 18.
    """
    g = space8.sid[(0, 1, 2, 3)]
    b = Belief(space8)
    assert {k: round(v * 35) for k, v in b.outcome_probs(g).items()} == {CORRECT: 1, ONE_AWAY: 16, WRONG: 18}
    b.update(g, WRONG)
    assert len(b) == 18
    m = b.marginals()
    # Under a uniform prior each surviving partition has weight 1/18 and two groups
    # {0,1,4,5}: survives (2-2 split) and appears in exactly one partition
    assert m[space8.sid[(0, 1, 4, 5)]] == pytest.approx(1 / 18)
    assert m[space8.sid[(0, 1, 2, 4)]] == 0.0  # would have been "one away"
    assert m[g] == 0.0


def test_toy_8_matches_brute_force(space8):
    """Arbitrary prior + feedback sequence vs. explicit enumeration of set partitions."""
    rng = np.random.default_rng(7)
    probs = rng.uniform(0.01, 0.95, len(space8.subsets))
    odds = probs / (1 - probs)
    all_parts = []
    for a in combinations(range(8), 4):
        if 0 in a:
            all_parts.append((a, tuple(sorted(set(range(8)) - set(a)))))
    assert len(all_parts) == 35
    for trial in range(30):
        truth = all_parts[rng.integers(35)]
        b = Belief(space8, probs)
        history = []
        for _ in range(3):
            g = space8.subsets[rng.integers(len(space8.subsets))]
            fb = feedback(g, truth)
            history.append((g, fb))
            b.update(space8.sid[g], fb)
            # brute force posterior over explicit partitions
            w = np.array([odds[space8.sid[p[0]]] * odds[space8.sid[p[1]]]
                          if all(feedback(h, p) == f for h, f in history) else 0.0 for p in all_parts])
            w /= w.sum()
            brute_marg = np.zeros(len(space8.subsets))
            for wi, p in zip(w, all_parts):
                for grp in p:
                    brute_marg[space8.sid[grp]] += wi
            np.testing.assert_allclose(b.marginals(), brute_marg, atol=1e-12)
            if fb == CORRECT:
                break


def test_feedback_semantics():
    truth = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15)]
    assert feedback({0, 1, 2, 3}, truth) == CORRECT
    assert feedback({0, 1, 2, 4}, truth) == ONE_AWAY
    assert feedback({0, 1, 4, 5}, truth) == WRONG
    assert feedback({0, 4, 8, 12}, truth) == WRONG
