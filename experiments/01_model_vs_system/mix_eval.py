"""Checks on the 350 held-out puzzles (test + extra), CPU only:
(1) equal-budget control: 8B 18+18 (one model, 36 attempts) vs 8B 9+9 + 14B 9+9 (two models, 36 attempts),
    each with and without code wordplay;
(2) the 14B checker on top of the two-model + wordplay setting (verdict features as in stack_eval).
Writes mix_eval.json."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from pathlib import Path
import numpy as np
HERE = _P.results_dir(__file__)
sys.path.insert(0, str(HERE)); sys.path.insert(0, str((_P.RESULTS / "05_dimensions/checker")))
import mix350 as M, stack  # noqa: E402
from samples_to_wins import CFG, P, POLS, S, SAMP, load_samples  # noqa: E402
from analyze import add_features  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.pipeline import _play_worker, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer  # noqa: E402
from src.subsets import sid  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402


def verdicts(split):
    v = {}
    for suf in ("", "_stack", "_mix"):
        f = (_P.RESULTS / "05_dimensions/checker") / "out" / f"qwen2.5-14b_{split}{suf}.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if "error" not in r:
                    v[(r["pid"], r["sid"])] = r
    return v


def main():
    tp, ep = train_fit_pids(CFG["train_fit_n"]), S["test"] + S["extra"]
    Lt = {**load_samples(SAMP / "llama3.1-8b_trainfit_s0-8.jsonl"), **load_samples(SAMP / "llama3.1-8b_trainfit_s9-17.jsonl")}
    Le = {}
    for sp in ("test", "extra"):
        for r in ("s0-8", "s9-17"):
            Le.update(load_samples(SAMP / f"llama3.1-8b_{sp}_{r}.jsonl"))
    Qt, Qe = load_samples(SAMP / "qwen2.5-14b_trainfit_s0-8.jsonl"), M.samples("qwen2.5-14b", "devtwo")
    wpt, wpe = stack.wp_cands("train"), {**stack.wp_cands("test"), **stack.wp_cands("extra")}
    vt, ve = verdicts("trainfit"), {**verdicts("test"), **verdicts("extra")}
    settings = {
        "8B 18+18": (lambda: M.feats(tp, Lt, Qt, 18, 0), lambda: M.feats(ep, Le, Qe, 18, 0)),
        "8B 9+9 + 14B 9+9": (lambda: M.feats(tp, Lt, Qt, 9, 9), lambda: M.feats(ep, Le, Qe, 9, 9)),
        "8B 18+18 + wordplay": (lambda: M.feats(tp, Lt, Qt, 18, 0, wpt), lambda: M.feats(ep, Le, Qe, 18, 0, wpe)),
        "two models + wordplay": (lambda: M.feats(tp, Lt, Qt, 9, 9, wpt), lambda: M.feats(ep, Le, Qe, 9, 9, wpe)),
        "two models + wordplay + checker": (lambda: add_features(M.feats(tp, Lt, Qt, 9, 9, wpt), vt),
                                            lambda: add_features(M.feats(ep, Le, Qe, 9, 9, wpe), ve)),
    }
    res, games = {}, {}
    for name, (a, b) in settings.items():
        sc = GroupScorer().fit(a()); dv = b()
        jobs = [(pol, f.puzzle, sc.group_probs(f), f.emb_mean, CFG) for f in dv for pol in POLS]
        g = {}
        with ProcessPoolExecutor(4) as ex:
            for pol, pid, gm in ex.map(_play_worker, jobs, chunksize=2):
                g.setdefault(pol, {})[pid] = gm
        games[name] = g
        rec = np.mean([[sid(t) in set(int(i) for i in f.ids) for t in f.puzzle.groups] for f in dv], 0)
        res[name] = {"recall_by_colour": rec.round(3).tolist(), "recall": float(rec.mean()),
                     "n_cands": float(np.mean([len(f.ids) for f in dv])),
                     "win": {pol: float(np.mean([g[pol][p]["won"] for p in ep])) for pol in POLS}}
        print(name, res[name], flush=True)
    pairs = [("8B 9+9 + 14B 9+9", "8B 18+18"), ("two models + wordplay", "8B 18+18 + wordplay"),
             ("two models + wordplay + checker", "two models + wordplay")]
    res["diffs"] = {f"{a} vs {b} {pol}": paired_diff(games[a][pol], games[b][pol], ep) for a, b in pairs for pol in POLS}
    (HERE / "mix_eval.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["diffs"], default=float))


if __name__ == "__main__":
    main()
