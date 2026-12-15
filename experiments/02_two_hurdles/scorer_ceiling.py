"""Scorer ceiling ("proposed-only oracle"), dev, pilot candidates (3+3), CPU only.

How much could ANY better scorer gain with today's candidates? Change only the scores of true
groups the front end actually proposed, then play P1/P2/P3 on dev:
  pilot       the real scorer (must reproduce committed dev games)
  top-rank    each proposed true group gets the board's highest candidate score (perfect ranking,
              no extra certainty)
  certain     each proposed true group gets probability 0.99 (perfect ranking and confidence)
Unproposed true groups keep their floor probability: recall is unchanged by construction.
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

HOME = _P.REPO
sys.path.insert(0, str(_P.REPO))
from src.config import ROUNDS  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.pipeline import _play_worker, load_features, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer  # noqa: E402
from src.subsets import sid  # noqa: E402

CFG, POLS = ROUNDS[1], ("P1_greedy", "P2_map", "P3_lookahead")


def main():
    P, S = load_all(), get_splits()
    scorer = GroupScorer().fit(load_features(CFG, train_fit_pids(CFG["train_fit_n"]), P))
    dev = load_features(CFG, S["dev"], P)
    variants = {}
    for name in ("pilot", "top-rank", "certain"):
        probs = {}
        for f in dev:
            p = scorer.group_probs(f).copy()
            prop_true = [sid(t) for t in f.puzzle.groups if sid(t) in set(int(i) for i in f.ids)]
            if name == "top-rank":
                p[prop_true] = p[f.ids].max()
            elif name == "certain":
                p[prop_true] = 0.99
            probs[f.puzzle.pid] = p
        jobs = [(pol, f.puzzle, probs[f.puzzle.pid], f.emb_mean, CFG) for f in dev for pol in POLS]
        g = {}
        with ProcessPoolExecutor(4) as ex:
            for pol, pid, gm in ex.map(_play_worker, jobs, chunksize=2):
                g.setdefault(pol, {})[pid] = gm
        variants[name] = g
        print(name, {pol: np.mean([x["won"] for x in g[pol].values()]) for pol in POLS}, flush=True)
    pids = S["dev"]
    repro = {pol: sum(json.loads(((_P.REPO / f"results/round1/dev/{pol}/{p}.json")).read_text())["won"] == variants["pilot"][pol][p]["won"] for p in pids) / len(pids) for pol in POLS}
    n_prop = [sum(sid(t) in set(int(i) for i in f.ids) for t in f.puzzle.groups) for f in dev]
    out = {"win": {v: {pol: float(np.mean([x["won"] for x in g[pol].values()])) for pol in POLS} for v, g in variants.items()},
           "diff_vs_pilot": {f"{pol} {v}": paired_diff(variants[v][pol], variants["pilot"][pol], pids) for v in ("top-rank", "certain") for pol in POLS},
           "repro_pilot_vs_committed": repro,
           "boards_by_n_true_proposed": {k: n_prop.count(k) for k in range(5)},
           "certain_P2_win_by_n_proposed": {k: float(np.mean([variants["certain"]["P2_map"][f.puzzle.pid]["won"] for f, n in zip(dev, n_prop) if n == k])) for k in range(5) if n_prop.count(k)}}
    _P.results_dir(__file__).joinpath("scorer_ceiling.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
