"""P2R: belief MAP with one-away repair, evaluated offline from the pilot cache (no GPU).

After a "one away" on guess g, exactly one of g's single-word swaps (3 words of g + 1 unsolved
word outside g) is a true group. Swaps the front end never proposed carry only the scorer's floor
probability eps, so the belief barely considers them. P2R raises each swap's group probability to
  p'(s) = max(p(s), beta * softmax_T(emb_mean over the swaps)[s])
and re-weights the live posterior accordingly (equivalent to having started from p').
Everything else is P2_map.

  python p2r.py tune      # grid over (beta, T) on the 120 scorer-fit train puzzles
  python p2r.py dev BETA T  # P2 vs P2R on dev (n = 100), paired bootstrap; the inclusion check

Reads ~/oneaway (code, cache) read-only; writes JSON next to this file.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = _P.REPO
sys.path.insert(0, str(REPO))
from src.belief import ONE_AWAY, logit  # noqa: E402
from src.config import ROUNDS  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.game import play  # noqa: E402
from src.pipeline import load_features, train_fit_pids  # noqa: E402
from src.policies import BeliefMAP, _valid_mask  # noqa: E402
from src.scorer import GroupScorer  # noqa: E402
from src.subsets import MASKS, sid  # noqa: E402

HERE = _P.results_dir(__file__)
CFG = ROUNDS[1]


class RepairMAP(BeliefMAP):
    name = "P2R_repair"

    def __init__(self, probs, tiebreak, beta=0.5, temp=0.05):
        super().__init__(probs, tiebreak)
        self.beta, self.temp = beta, temp

    def observe(self, state, g, fb):
        super().observe(state, g, fb)
        if fb != ONE_AWAY:
            return
        gm = int(MASKS[g])
        ok = _valid_mask(state)
        swaps = np.flatnonzero((np.bitwise_count(MASKS & gm) == 3) & ok)
        if len(swaps) == 0:
            return
        z = self.tiebreak[swaps] / self.temp
        q = np.exp(z - z.max())
        q = self.beta * q / q.sum()
        p_old = self.probs[swaps]
        p_new = np.maximum(p_old, q)
        d = np.zeros(len(self.probs))
        d[swaps] = logit(p_new) - logit(p_old)
        b = self.belief
        b.logw = b.logw + d[b.parts].sum(1)
        b._normalize()


def _worker(args):
    kind, puzzle, probs, emb, beta, temp = args
    pol = BeliefMAP(probs, emb) if kind == "P2" else RepairMAP(probs, emb, beta, temp)
    g = play(puzzle, pol)
    h = g["history"]
    oa = sum(a["feedback"] == ONE_AWAY for a in h[:-1])
    rep = sum(a["feedback"] == ONE_AWAY and b["feedback"] == "correct" for a, b in zip(h, h[1:]))
    return puzzle.pid, {"won": g["won"], "mistakes": g["mistakes"], "groups": g["groups_solved"], "oa": oa, "rep": rep}


def setup():
    puzzles, splits = load_all(), get_splits()
    train = load_features(CFG, train_fit_pids(CFG["train_fit_n"]), puzzles)
    scorer = GroupScorer().fit(train)
    return puzzles, splits, scorer, train


def run(feats, scorer, kind, beta=0.0, temp=1.0):
    jobs = [(kind, f.puzzle, scorer.group_probs(f), f.emb_mean, beta, temp) for f in feats]
    with ProcessPoolExecutor(4) as ex:
        return dict(ex.map(_worker, jobs, chunksize=4))


def summ(r):
    oa = sum(v["oa"] for v in r.values())
    return {"win": float(np.mean([v["won"] for v in r.values()])), "repair": sum(v["rep"] for v in r.values()) / max(oa, 1),
            "one_aways": oa, "mean_groups": float(np.mean([v["groups"] for v in r.values()]))}


def main():
    mode = sys.argv[1]
    puzzles, splits, scorer, train = setup()
    if mode == "tune":
        base = run(train, scorer, "P2")
        out = {"P2": summ(base), "grid": []}
        print("P2 train", out["P2"], flush=True)
        for beta in (0.2, 0.5, 0.8):
            for temp in (0.02, 0.05, 0.1):
                s = summ(run(train, scorer, "P2R", beta, temp))
                out["grid"].append({"beta": beta, "temp": temp, **s})
                print(beta, temp, s, flush=True)
        (HERE / "tune_train.json").write_text(json.dumps(out, indent=1))
    elif mode == "dev":
        beta, temp = float(sys.argv[2]), float(sys.argv[3])
        dev = load_features(CFG, splits["dev"], puzzles)
        a, b = run(dev, scorer, "P2"), run(dev, scorer, "P2R", beta, temp)
        pids = sorted(a)
        out = {"beta": beta, "temp": temp, "P2": summ(a), "P2R": summ(b),
               "P2R_minus_P2": paired_diff(b, a, pids), "games": {"P2": a, "P2R": b}}
        print({k: v for k, v in out.items() if k != "games"})
        (HERE / f"dev_b{beta}_t{temp}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
