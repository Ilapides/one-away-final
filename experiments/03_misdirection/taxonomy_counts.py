"""Counts behind the four kinds of misdirection (report section 5.4), from the best-guess player's round-1 games
on the 100 development puzzles. No model calls.

  - shape of every wrong guess: one away (3+1), two and two (2+2), two-one-one (2+1+1), one each (1+1+1+1)
  - for one-away guesses, which colour level the out-of-place word really belongs to
  - two-and-two guesses the player rated more likely than not to be a real group
  - for the example boards, whether each real group was among the candidates the games used
Writes taxonomy_counts.json.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from collections import Counter
from pathlib import Path

REPO = _P.REPO
sys.path.insert(0, str(REPO))
from src.config import ROUNDS  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402
from src.pipeline import load_features  # noqa: E402
from src.subsets import sid  # noqa: E402

CFG = ROUNDS[1]
P = load_all()
DEV = get_splits()["dev"]
GAMES = REPO / "results/round1/dev/P2_map"
EXAMPLES = ["2024-04-06", "2024-02-01", "2024-01-25", "2025-01-31", "2024-09-09"]


def main():
    shapes, decoy_level, phantom_likely = Counter(), Counter(), []
    for pid in DEV:
        groups = [{P[pid].words[i] for i in g} for g in P[pid].groups]
        for h in json.loads((GAMES / f"{pid}.json").read_text())["history"]:
            if h["feedback"] == "correct":
                continue
            overlap = sorted((len(set(h["guess"]) & g) for g in groups), reverse=True)
            shape = "+".join(str(k) for k in overlap if k)
            shapes[shape] += 1
            if shape == "3+1":
                home = next(gi for gi, g in enumerate(groups) if len(set(h["guess"]) & g) == 1)
                decoy_level[home] += 1
            if shape == "2+2" and h["marginal"] > 0.5:
                phantom_likely.append({"pid": pid, "guess": h["guess"], "rated": h["marginal"]})
    feats = {f.puzzle.pid: f for f in load_features(CFG, DEV, P)}
    suggested = {}
    for pid in EXAMPLES:
        f, ids = feats[pid], {int(i) for i in feats[pid].ids}
        suggested[pid] = [{"group": sorted(f.puzzle.words[i] for i in g), "level": lv, "suggested": sid(g) in ids}
                          for lv, g in enumerate(f.puzzle.groups)]
    out = {"wrong_guesses": sum(shapes.values()), "shapes": dict(shapes),
           "one_away_decoy_word_level": {str(k): v for k, v in sorted(decoy_level.items())},
           "two_and_two_rated_above_half": phantom_likely, "example_boards_suggested": suggested}
    _P.results_dir(__file__).joinpath("taxonomy_counts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "example_boards_suggested"}, indent=1))
    for pid, rows in suggested.items():
        print(pid, [(r["group"][:2], r["suggested"]) for r in rows])


if __name__ == "__main__":
    main()
