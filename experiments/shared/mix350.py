"""Two-model suggester mix on the 350 test + extra puzzles (CPU). Needs the 14B 9+9 samples for test and
extra. Scorers fitted on train-fit at the same mixture. Compares: 8B 3+3 (current), 8B 9+9,
8B 9+9 + 14B 9+9, and 8B 9+9 + 14B 9+9 + code wordplay. No 8B 18+18 control here (not sampled)."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
HERE = _P.results_dir(__file__)
sys.path.insert(0, str(HERE))
from samples_to_wins import CFG, P, POLS, S, SAMP, load_samples  # noqa: E402
import stack  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.pipeline import CAND_DIR, _play_worker, cand_key, load_features, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer, featurize  # noqa: E402
from src.subsets import sid  # noqa: E402
PR = ("suggest_v3b", "suggest_v3c")


def samples(model, split):
    d = {}
    for sp in (["test", "extra"] if split == "devtwo" else [split]):
        d.update(load_samples(SAMP / f"{model}_{sp}_s0-8.jsonl"))
    return d


def feats(pids, l8, q14, k8, k14, wp=None):
    out = []
    for pid in pids:
        raw = json.loads((CAND_DIR / cand_key(CFG) / f"{pid}.json").read_text())
        smp = [l8[(pid, v, s)] for v in PR for s in range(k8)] + [q14.get((pid, v, s), []) for v in PR for s in range(k14)]
        w = (wp or {}).get(pid, {})
        f = featurize(P[pid], {"samples": smp, "sim": raw["sim"]}, len(smp), CFG["n_embed"], extra_ids=list(w))
        if wp is not None:
            col = np.array([[float(int(i) in w), w.get(int(i), 0.0)] for i in f.ids]).reshape(len(f.ids), 2)
            f = replace(f, X=np.hstack([f.X, col]))
        out.append(f)
    return out


def main():
    tp, ep = train_fit_pids(CFG["train_fit_n"]), S["test"] + S["extra"]
    Lt, Qt = load_samples(SAMP / "llama3.1-8b_trainfit_s0-8.jsonl"), load_samples(SAMP / "qwen2.5-14b_trainfit_s0-8.jsonl")
    Le, Qe = samples("llama3.1-8b", "devtwo"), samples("qwen2.5-14b", "devtwo")
    wpt, wpe = stack.wp_cands("train"), {**stack.wp_cands("test"), **stack.wp_cands("extra")}
    settings = {
        "8B 3+3": (lambda: load_features(CFG, tp, P), lambda: load_features(CFG, ep, P)),
        "8B 9+9": (lambda: feats(tp, Lt, Qt, 9, 0), lambda: feats(ep, Le, Qe, 9, 0)),
        "8B 9+9 + 14B 9+9": (lambda: feats(tp, Lt, Qt, 9, 9), lambda: feats(ep, Le, Qe, 9, 9)),
        "8B 9+9 + 14B 9+9 + wordplay": (lambda: feats(tp, Lt, Qt, 9, 9, wpt), lambda: feats(ep, Le, Qe, 9, 9, wpe)),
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
                     "win": {pol: float(np.mean([g[pol][p]["won"] for p in ep])) for pol in POLS}}
        print(name, res[name], flush=True)
    pairs = [("8B 9+9 + 14B 9+9", "8B 9+9"), ("8B 9+9 + 14B 9+9", "8B 3+3"), ("8B 9+9 + 14B 9+9 + wordplay", "8B 3+3")]
    res["diffs"] = {f"{a} vs {b} {pol}": paired_diff(games[a][pol], games[b][pol], ep) for a, b in pairs for pol in POLS}
    (HERE / "mix350.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["diffs"], default=float))


if __name__ == "__main__":
    main()
