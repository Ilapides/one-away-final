"""Symbolic belief model over complete solutions (partitions into groups of 4).

Feedback semantics (NYT Connections). A guess g of 4 unsolved words is compared to the
true groups; let k = max overlap of g with any true group.
  k == 4 -> "correct"
  k == 3 -> "one away"   (the game shows "One away..." exactly when 3 of 4 share a group)
  k <= 2 -> "wrong"      (plain mistake; so a wrong guess also rules out every partition
                          in which some group shares exactly 3 words with g)
Because guesses are disjoint from solved groups, overlaps with solved groups are 0 and
the same rule applies unchanged after some groups are solved.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from .data import ROOT

PRECOMP_DIR = ROOT / "data" / "precomputed"
CORRECT, ONE_AWAY, WRONG = "correct", "one_away", "wrong"
OUTCOMES = (CORRECT, ONE_AWAY, WRONG)


def n_partitions(n: int) -> int:
    k = n // 4
    out = 1
    rem = n
    for _ in range(k):
        out *= comb(rem - 1, 3)  # the smallest remaining word anchors the next group
        rem -= 4
    return out


class Space:
    """All 4-subsets and all partitions of an n-word board (n = 16 for the real game)."""

    def __init__(self, n: int = 16, cache: bool = True):
        self.n = n
        self.subsets = list(combinations(range(n), 4))
        self.sid = {s: i for i, s in enumerate(self.subsets)}
        self.masks = np.array([sum(1 << w for w in s) for s in self.subsets], dtype=np.int64)
        self.members = np.array(self.subsets, dtype=np.int16)
        part_path = PRECOMP_DIR / f"partitions_{n}.npy"
        inter_path = PRECOMP_DIR / f"intersections_{n}.npy"
        if cache and part_path.exists() and inter_path.exists():
            self.partitions = np.load(part_path)
            self.inter = np.load(inter_path)
        else:
            self.partitions = self._enumerate_partitions()
            self.inter = np.bitwise_count(self.masks[:, None] & self.masks[None, :]).astype(np.int8)
            if cache:
                PRECOMP_DIR.mkdir(parents=True, exist_ok=True)
                np.save(part_path, self.partitions)
                np.save(inter_path, self.inter)
        assert len(self.partitions) == n_partitions(n), (len(self.partitions), n_partitions(n))

    def _enumerate_partitions(self) -> np.ndarray:
        full = (1 << self.n) - 1
        mask_to_id = {int(m): i for i, m in enumerate(self.masks)}
        # groups anchored at each word w: subsets whose smallest member is w
        anchored = {w: [s for s in self.subsets if s[0] == w] for w in range(self.n)}
        out = []

        def rec(used: int, acc: list[int]):
            if used == full:
                out.append(acc.copy())
                return
            w = (~used & full & -(~used & full)).bit_length() - 1  # smallest unused word
            for s in anchored[w]:
                m = int(self.masks[self.sid[s]])
                if m & used == 0:
                    acc.append(mask_to_id[m])
                    rec(used | m, acc)
                    acc.pop()

        rec(0, [])
        return np.array(out, dtype=np.int16)


@lru_cache(maxsize=4)
def get_space(n: int = 16) -> Space:
    return Space(n)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


class Belief:
    """Posterior over the partitions still consistent with all feedback so far."""

    def __init__(self, space: Space, group_probs: np.ndarray | None = None, *, _parts=None, _logw=None,
                 _idx=None):
        self.space = space
        if _parts is not None:
            self.parts, self.logw, self.idx = _parts, _logw, _idx
            return
        self.parts = space.partitions
        self.idx = np.arange(len(self.parts))  # original partition ids of alive rows
        if group_probs is None:
            self.logw = np.zeros(len(self.parts))
        else:
            # P(partition) ∝ prod_{g in part} p_g * prod_{g not in part} (1-p_g) ∝ prod_{g in part} odds(g)
            self.logw = logit(np.asarray(group_probs, dtype=np.float64))[self.parts].sum(1)
        self._normalize()

    def _normalize(self):
        if len(self.logw) == 0:
            raise ValueError("feedback is inconsistent with every partition")
        self.logw = self.logw - (self.logw.max() + np.log(np.exp(self.logw - self.logw.max()).sum()))

    def copy(self) -> "Belief":
        return Belief(self.space, _parts=self.parts, _logw=self.logw, _idx=self.idx)

    @property
    def weights(self) -> np.ndarray:
        return np.exp(self.logw)

    def __len__(self):
        return len(self.parts)

    def max_overlap(self, g: int) -> np.ndarray:
        return self.space.inter[g][self.parts].max(1)

    @staticmethod
    def keep_mask(maxov: np.ndarray, outcome: str) -> np.ndarray:
        if outcome == CORRECT:
            return maxov == 4
        if outcome == ONE_AWAY:
            return maxov == 3
        if outcome == WRONG:
            return maxov <= 2
        raise ValueError(outcome)

    def update(self, g: int, outcome: str) -> "Belief":
        keep = self.keep_mask(self.max_overlap(g), outcome)
        self.parts, self.logw, self.idx = self.parts[keep], self.logw[keep], self.idx[keep]
        self._normalize()
        return self

    def outcome_probs(self, g: int) -> dict[str, float]:
        mo, w = self.max_overlap(g), self.weights
        return {CORRECT: float(w[mo == 4].sum()), ONE_AWAY: float(w[mo == 3].sum()), WRONG: float(w[mo <= 2].sum())}

    def marginals(self) -> np.ndarray:
        """P(subset is a true group | feedback) for every subset."""
        return np.bincount(self.parts.ravel(), weights=np.repeat(self.weights, self.parts.shape[1]),
                           minlength=len(self.space.subsets))

    def prob_of(self, partition_ids) -> float:
        """Posterior probability of a specific partition given as subset ids."""
        target = np.sort(np.asarray(partition_ids))
        hit = (np.sort(self.parts, axis=1) == target).all(1)
        return float(self.weights[hit].sum())

    def truncated(self, max_parts: int, min_mass: float = 1.0) -> "Belief":
        """Top partitions by weight (renormalized): a cheap approximation for lookahead."""
        if len(self) <= max_parts:
            return self.copy()
        top = np.argpartition(-self.logw, max_parts)[:max_parts]
        b = Belief(self.space, _parts=self.parts[top], _logw=self.logw[top], _idx=self.idx[top])
        b._normalize()
        return b


def feedback(guess: set[int] | frozenset[int], truth_groups) -> str:
    """Game feedback for a guess against the true groups (used by the simulator and tests)."""
    k = max(len(set(guess) & set(t)) for t in truth_groups)
    return CORRECT if k == 4 else ONE_AWAY if k == 3 else WRONG
