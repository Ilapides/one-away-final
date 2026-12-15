"""Re-asking on the remaining words, checked on the 350 test + extra puzzles (CPU).
Needs out/{trainfit,test,extra}.jsonl. Usage: residual_play350.py [pilot|mix]
  pilot: base = current solver (8B 3+3), as in residual_play.py on dev.
  mix:   base = 8B 9+9 + 14B 9+9 + code wordplay (shared/mix350.py's best setting); the residual scorer
         is refit on train-fit with the same base features.
Writes residual_play_devtwo_{base}.json."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
HERE = _P.results_dir(__file__)
sys.path.insert(0, str((_P.EXP / "shared")))
import residual_play as R  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.pipeline import load_features, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer  # noqa: E402
from src.subsets import MASKS, N_SUBSETS  # noqa: E402


def base_feats(base, tp, ep):
    if base == "pilot":
        return load_features(R.CFG, tp, R.P), load_features(R.CFG, ep, R.P)
    import mix350 as M, stack
    from samples_to_wins import SAMP, load_samples
    Lt, Qt = load_samples(SAMP / "llama3.1-8b_trainfit_s0-8.jsonl"), load_samples(SAMP / "qwen2.5-14b_trainfit_s0-8.jsonl")
    Le, Qe = M.samples("llama3.1-8b", "devtwo"), M.samples("qwen2.5-14b", "devtwo")
    wpt, wpe = stack.wp_cands("train"), {**stack.wp_cands("test"), **stack.wp_cands("extra")}
    return M.feats(tp, Lt, Qt, 9, 9, wpt), M.feats(ep, Le, Qe, 9, 9, wpe)


def main(base):
    tp, ep = train_fit_pids(R.CFG["train_fit_n"]), R.S["test"] + R.S["extra"]
    rt = R.residual_samples("trainfit")
    re_ = {**R.residual_samples("test"), **R.residual_samples("extra")}
    ftr, fev = base_feats(base, tp, ep)
    scorer = GroupScorer().fit(ftr)
    Xs, ys, miss, nonc = [], [], 0, 0
    for f in ftr:
        for m in R.boards(f.puzzle):
            ids, X, y = R.rows_for(f, m, rt.get((f.puzzle.pid, m), []))
            Xs.append(X); ys.append(y)
            n_in = sum(1 for i in range(N_SUBSETS) if MASKS[i] & ~m == 0)
            miss += (bin(m).count("1") // 4) - y.sum(); nonc += n_in - len(ids)
    rmodel = CalibratedClassifierCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), method="sigmoid", cv=5)
    rmodel.fit(np.vstack(Xs), np.concatenate(ys))
    eps = (miss + 1) / (nonc + 2)
    jobs, recall = [], {"12": [], "8": []}
    for f in fev:
        probs = scorer.group_probs(f)
        table = {}
        for m in R.boards(f.puzzle):
            ids, X, y = R.rows_for(f, m, re_.get((f.puzzle.pid, m), []))
            p = probs.copy()
            inside = np.array([MASKS[i] & ~m == 0 for i in range(N_SUBSETS)])
            p[inside] = eps
            if len(ids):
                p[ids] = np.clip(rmodel.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
            table[m] = p
            recall[str(bin(m).count("1"))].append(float(y.sum()) / (bin(m).count("1") // 4))
        for name in ("P2_map", "P2_resuggest", "P3_lookahead", "P3_resuggest"):
            jobs.append((name, f.puzzle, probs, f.emb_mean, table))
    g = defaultdict(dict)
    with ProcessPoolExecutor(4) as ex:
        for name, pid, gm in ex.map(R._worker, jobs, chunksize=2):
            g[name][pid] = gm
    res = {"base": base, "n": len(ep),
           "win": {k: float(np.mean([x["won"] for x in v.values()])) for k, v in g.items()},
           "groups_solved": {k: float(np.mean([x["groups_solved"] for x in v.values()])) for k, v in g.items()},
           "residual_recall": {k: float(np.mean(v)) for k, v in recall.items()},
           "diff": {"P2": paired_diff(g["P2_resuggest"], g["P2_map"], ep), "P3": paired_diff(g["P3_resuggest"], g["P3_lookahead"], ep)}}
    (HERE / f"residual_play_devtwo_{base}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pilot")
