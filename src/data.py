"""Puzzle loading and fixed train/dev/test splits."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "connections-data" / "data" / "all_puzzles.jsonl"
SPLIT_FILE = ROOT / "splits" / "splits.json"

CUTOFF = "2024-01-01"  # llama3.1 knowledge cutoff is December 2023
SPLIT_SEED = 0
SPLIT_SIZES = {"train": 300, "dev": 100, "test": 200}
N_PRE_CUTOFF = 60
N_EXTRA = 150  # reserve for the decision rule's "CI straddles a threshold" case


@dataclass(frozen=True)
class Puzzle:
    pid: str                       # ISO date, unique per puzzle
    words: tuple[str, ...]         # 16 words; index = board position used everywhere
    groups: tuple[tuple[int, ...], ...]  # 4 sorted index tuples, in difficulty order 0..3
    titles: tuple[str, ...]

    @property
    def group_sets(self) -> list[frozenset[int]]:
        return [frozenset(g) for g in self.groups]


def _parse(row: dict) -> Puzzle | None:
    cats = row["categories"]
    if any(card.get("type") == "image" for c in cats for card in c["cards"]):
        return None  # image cards cannot be played by a text-only model
    # Board order: sort words alphabetically so position carries no information
    # about the answer (the raw file lists cards grouped by category).
    words = sorted(card["content"].strip().upper() for c in cats for card in c["cards"])
    if len(words) != 16 or len(set(words)) != 16:
        return None
    idx = {w: i for i, w in enumerate(words)}
    groups = tuple(tuple(sorted(idx[card["content"].strip().upper()] for card in c["cards"])) for c in cats)
    return Puzzle(row["date"], tuple(words), groups, tuple(c["title"] for c in cats))


def load_all() -> dict[str, Puzzle]:
    out = {}
    with open(DATA_FILE) as f:
        for line in f:
            p = _parse(json.loads(line))
            if p is not None:
                out[p.pid] = p
    return out


def make_splits(puzzles: dict[str, Puzzle]) -> dict[str, list[str]]:
    post = sorted(pid for pid in puzzles if pid >= CUTOFF)
    pre = sorted(pid for pid in puzzles if pid < CUTOFF)
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(post)
    rng.shuffle(pre)
    splits, i = {}, 0
    for name, n in SPLIT_SIZES.items():
        splits[name] = sorted(post[i:i + n])
        i += n
    splits["extra"] = sorted(post[i:i + N_EXTRA])
    splits["unused"] = sorted(post[i + N_EXTRA:])
    splits["pre_cutoff"] = sorted(pre[:N_PRE_CUTOFF])
    return splits


def get_splits() -> dict[str, list[str]]:
    """Create splits on first call; afterwards always read them from disk."""
    if SPLIT_FILE.exists():
        return json.loads(SPLIT_FILE.read_text())
    splits = make_splits(load_all())
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(splits, indent=1))
    return splits


def train_fit_pids(n: int) -> list[str]:
    """The first n train puzzles in seed-0 *draw* order: a uniform random subset of train.

    splits.json stores train sorted by date, so its literal first n would be the oldest puzzles.
    The draw order is reproduced exactly from make_splits and checked against the frozen split.
    """
    splits = get_splits()
    post = sorted(pid for pid in load_all() if pid >= CUTOFF)
    random.Random(SPLIT_SEED).shuffle(post)
    drawn = post[:SPLIT_SIZES["train"]]
    assert sorted(drawn) == splits["train"], "draw order does not reproduce the frozen train split"
    return sorted(drawn[:n])
