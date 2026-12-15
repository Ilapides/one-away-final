"""Turn verifier answers into scorer features and test them on dev (CPU).

New features per candidate (zero, with verified=0, outside the top K the LLM saw):
  verified       1 if the LLM checked this candidate
  fit_own        share of the candidate's 4 words the LLM listed as fitting its own named link
  fit_extra      number of OTHER board words it listed as fitting (5+ fitting words = decoy signature)
  confidence     the LLM's 1-5 rating / 5
  no_link        1 if it answered "none"
Refit the calibrated logistic regression on the 120 train-fit puzzles with these columns added,
play P1/P2/P3 on dev, and compare with the pilot scorer (paired bootstrap).

  python analyze.py MODEL      (e.g. llama3.1-8b, qwen2.5-14b)
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, re, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = _P.results_dir(__file__)
sys.path.insert(0, str(_P.REPO))
from src.config import ROUNDS  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.pipeline import _play_worker, load_features, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer  # noqa: E402
from src.subsets import MASKS  # noqa: E402

CFG, POLS = ROUNDS[1], ("P1_greedy", "P2_map", "P3_lookahead")


def fitting_words(fits, board):
    toks = set()
    for s in fits:
        u = re.sub(r"[^A-Z0-9' ]", " ", s.upper())
        toks.add(u.strip()); toks.update(u.split())
    return {i for i, w in enumerate(board) if w.upper() in toks}


def load_verdicts(model, split):
    v = {}
    for line in (HERE / "out" / f"{model}_{split}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "error" not in r:
            v[(r["pid"], r["sid"])] = r
    return v


def add_features(feats, verdicts):
    out = []
    for f in feats:
        board = list(f.puzzle.words)
        rows = []
        for sid in f.ids:
            r = verdicts.get((f.puzzle.pid, int(sid)))
            if r is None:
                rows.append([0, 0, 0, 0, 0]); continue
            own = {b for b in range(16) if MASKS[sid] >> b & 1}
            fit = fitting_words(r["fits"], board)
            conf = r.get("confidence") or 0
            conf = min(max(float(conf), 0), 5) / 5 if isinstance(conf, (int, float)) else 0
            nolink = float(r["connection"].strip().lower() in ("none", "no", "", "n/a"))
            rows.append([1, len(fit & own) / 4, min(len(fit - own), 6), conf, nolink])
        out.append(replace(f, X=np.hstack([f.X, np.array(rows, dtype=float).reshape(len(f.ids), 5)])))
    return out


def play(feats, scorer):
    jobs = [(pol, f.puzzle, scorer.group_probs(f), f.emb_mean, CFG) for f in feats for pol in POLS]
    g = {}
    with ProcessPoolExecutor(4) as ex:
        for pol, pid, gm in ex.map(_play_worker, jobs, chunksize=2):
            g.setdefault(pol, {})[pid] = gm
    return g


def ranking(feats, scorer):
    p = np.concatenate([scorer.predict(f) for f in feats]); y = np.concatenate([f.y for f in feats])
    ranks, decoy_wins = [], 0
    for f in feats:
        pr = scorer.predict(f); r = np.argsort(np.argsort(-pr)) + 1
        tr = r[f.y.astype(bool)]; ranks += list(tr)
        # proposed true group beaten by an overlapping wrong candidate (shares 3 words)
        for j in np.flatnonzero(f.y):
            ov = [k for k in range(len(f.ids)) if not f.y[k] and bin(MASKS[f.ids[k]] & MASKS[f.ids[j]]).count("1") == 3]
            decoy_wins += any(pr[k] > pr[j] for k in ov)
    return {"auc": float(roc_auc_score(y, p)), "true_rank_median": float(np.median(ranks)),
            "true_in_top4": float(np.mean(np.array(ranks) <= 4)),
            "true_beaten_by_overlapping_decoy": decoy_wins / max(1, int(y.sum()))}


def main():
    model = sys.argv[1]
    P, S = load_all(), get_splits()
    tp = train_fit_pids(CFG["train_fit_n"])
    tr0, dv0 = load_features(CFG, tp, P), load_features(CFG, S["dev"], P)
    tr1 = add_features(tr0, load_verdicts(model, "trainfit"))
    dv1 = add_features(dv0, load_verdicts(model, "dev"))
    res, games = {}, {}
    for name, tr, dv in (("pilot", tr0, dv0), ("verifier", tr1, dv1)):
        sc = GroupScorer().fit(tr)
        games[name] = play(dv, sc)
        res[name] = {**ranking(dv, sc), "win": {pol: float(np.mean([x["won"] for x in games[name][pol].values()])) for pol in POLS}}
        if name == "verifier":
            lr = sc.model.calibrated_classifiers_[0].estimator[-1]
            res[name]["coef_new_features"] = dict(zip(["verified", "fit_own", "fit_extra", "confidence", "no_link"],
                                                      lr.coef_[0][-5:].round(3).tolist()))
        print(name, res[name], flush=True)
    res["diff_verifier_minus_pilot"] = {pol: paired_diff(games["verifier"][pol], games["pilot"][pol], S["dev"]) for pol in POLS}
    (HERE / f"result_{model}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["diff_verifier_minus_pilot"], default=float))


if __name__ == "__main__":
    main()
