"""Indexing of the C(16,4) = 1820 four-word subsets of a 16-word board."""
from __future__ import annotations

from itertools import combinations

import numpy as np

N_WORDS = 16
SUBSETS: list[tuple[int, ...]] = list(combinations(range(N_WORDS), 4))
N_SUBSETS = len(SUBSETS)  # 1820
SUBSET_ID: dict[tuple[int, ...], int] = {s: i for i, s in enumerate(SUBSETS)}
# Bitmask per subset (16 bits), handy for fast overlap checks.
MASKS = np.array([sum(1 << w for w in s) for s in SUBSETS], dtype=np.int64)
MEMBERS = np.array(SUBSETS, dtype=np.int16)  # (1820, 4)


def sid(group) -> int:
    return SUBSET_ID[tuple(sorted(group))]
