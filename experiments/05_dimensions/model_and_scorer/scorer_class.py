"""Does a more flexible scorer (gradient boosting) beat the calibrated logistic regression?
Same pilot candidates and features, dev, CPU only. Reports AUC, rank of proposed true groups,
P1/P2/P3 wins and paired diffs vs LR (which must reproduce committed dev games)."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
HOME = _P.REPO; sys.path.insert(0, str(_P.REPO))
from src.config import ROUNDS
from src.data import get_splits, load_all
from src.evaluate import paired_diff
from src.pipeline import _play_worker, load_features, train_fit_pids
from src.scorer import GroupScorer
from src.subsets import sid

CFG, POLS = ROUNDS[1], ("P1_greedy", "P2_map", "P3_lookahead")

def gbm():
    s = GroupScorer()
    s.model = CalibratedClassifierCV(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                     max_leaf_nodes=15, l2_regularization=1.0, random_state=0), method="sigmoid", cv=5)
    return s

def main():
    P, S = load_all(), get_splits()
    tr = load_features(CFG, train_fit_pids(CFG["train_fit_n"]), P)
    dev = load_features(CFG, S["dev"], P)
    out, games = {}, {}
    for name, sc in (("LR", GroupScorer()), ("GBM", gbm())):
        sc.fit(tr)
        p = np.concatenate([sc.predict(f) for f in dev]); y = np.concatenate([f.y for f in dev])
        top4 = []
        for f in dev:
            pr = sc.predict(f); order = np.argsort(-pr)[:4]
            top4 += [bool(f.y[i]) for i in order]
        ranks = []
        for f in dev:
            pr = sc.predict(f); r = np.argsort(np.argsort(-pr)) + 1
            ranks += list(r[f.y.astype(bool)])
        jobs = [(pol, f.puzzle, sc.group_probs(f), f.emb_mean, CFG) for f in dev for pol in POLS]
        g = {}
        with ProcessPoolExecutor(4) as ex:
            for pol, pid, gm in ex.map(_play_worker, jobs, chunksize=2):
                g.setdefault(pol, {})[pid] = gm
        games[name] = g
        out[name] = {"auc": float(roc_auc_score(y, p)), "true_rank_median": float(np.median(ranks)),
                     "true_in_top4_share": float(np.mean([r <= 4 for r in ranks])), "precision_top4": float(np.mean(top4)),
                     "win": {pol: float(np.mean([x["won"] for x in g[pol].values()])) for pol in POLS}}
        print(name, out[name], flush=True)
    out["repro_LR_vs_committed"] = {pol: float(np.mean([json.loads(((_P.REPO / f"results/round1/dev/{pol}/{p}.json")).read_text())["won"] == games["LR"][pol][p]["won"] for p in S["dev"]])) for pol in POLS}
    out["diff_GBM_minus_LR"] = {pol: paired_diff(games["GBM"][pol], games["LR"][pol], S["dev"]) for pol in POLS}
    _P.results_dir(__file__).joinpath("scorer_class.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))

if __name__ == "__main__":
    main()
