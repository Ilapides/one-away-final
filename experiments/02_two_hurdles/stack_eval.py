"""Stacked additions on dev (CPU): which combination meets the inclusion rule
(dev wins >= the base best-guess player)? Settings, each with its own scorer refit on train-fit:
  pilot          3+3 samples (committed setting)
  s9             9+9 samples
  s9+wp          9+9 samples + code wordplay candidates
  s9+wp+ver      ... + 14B verifier features (top 30 of the stacked ranking)
  pilot+ver      3+3 samples + 14B verifier (top 20)
Paired differences vs pilot for P1/P2/P3.   python stack_eval.py [dev|devtwo] [comma-separated settings, must include pilot]
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = _P.results_dir(__file__)
sys.path.insert(0, str(HERE)); sys.path.insert(0, str((_P.RESULTS / "05_dimensions/checker")))
import stack  # noqa: E402
from analyze import add_features, load_verdicts, ranking  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.pipeline import _play_worker, load_features, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer  # noqa: E402
from src.subsets import sid  # noqa: E402
CFG, P, S = stack.CFG, stack.P, stack.S
POLS = ("P1_greedy", "P2_map", "P3_lookahead")
MODEL = "qwen2.5-14b"


def verdicts(split):
    v = {}
    for suf in ("", "_stack"):
        f = (_P.RESULTS / "05_dimensions/checker") / "out" / f"{MODEL}_{split}{suf}.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if "error" not in r:
                    v[(r["pid"], r["sid"])] = r
    return v


def play(fs, sc):
    jobs = [(pol, f.puzzle, sc.group_probs(f), f.emb_mean, CFG) for f in fs for pol in POLS]
    g = {}
    with ProcessPoolExecutor(4) as ex:
        for pol, pid, gm in ex.map(_play_worker, jobs, chunksize=2):
            g.setdefault(pol, {})[pid] = gm
    return g


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "dev"
    evals = ["dev"] if which == "dev" else ["test", "extra"]
    tp = train_fit_pids(CFG["train_fit_n"])
    vt = verdicts("trainfit")
    ve = {}
    for s in evals:
        ve.update(verdicts(s))
    pids = sum((S[s] for s in evals), [])

    def ev(fn):
        return sum((fn(s) for s in evals), [])
    settings = {
        "pilot": (lambda: load_features(CFG, tp, P), lambda: ev(lambda s: load_features(CFG, S[s], P))),
        "pilot+ver": (lambda: add_features(load_features(CFG, tp, P), vt), lambda: add_features(ev(lambda s: load_features(CFG, S[s], P)), ve)),
        "s9": (lambda: stack.feats("trainfit", 9, False), lambda: ev(lambda s: stack.feats(s, 9, False))),
        "s9+wp": (lambda: stack.feats("trainfit", 9, True), lambda: ev(lambda s: stack.feats(s, 9, True))),
        "s9+wp+ver": (lambda: add_features(stack.feats("trainfit", 9, True), vt), lambda: add_features(ev(lambda s: stack.feats(s, 9, True)), ve)),
    }
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(settings)
    settings = {k: v for k, v in settings.items() if k in only}
    res, games = {}, {}
    for name, (trf, evf) in settings.items():
        tr, dv = trf(), evf()
        sc = GroupScorer().fit(tr)
        games[name] = play(dv, sc)
        rec = np.mean([[sid(t) in set(int(i) for i in f.ids) for t in f.puzzle.groups] for f in dv], 0)
        res[name] = {"recall_by_colour": rec.round(3).tolist(), **ranking(dv, sc),
                     "win": {pol: float(np.mean([games[name][pol][p]["won"] for p in pids])) for pol in POLS}}
        print(name, res[name], flush=True)
    res["diff_vs_pilot"] = {f"{n} {pol}": paired_diff(games[n][pol], games["pilot"][pol], pids) for n in settings if n != "pilot" for pol in POLS}
    res["n"] = len(pids)
    (HERE / f"stack_eval_{which}{'_' + '+'.join(only) if len(sys.argv) > 2 else ''}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["diff_vs_pilot"], indent=0, default=float))


if __name__ == "__main__":
    main()
