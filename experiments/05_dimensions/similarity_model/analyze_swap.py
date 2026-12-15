"""Analysis (CPU, dev): pilot pipeline with the embedding similarities swapped.
Embedding-only recall (top 100 most cohesive subsets), pipeline recall, wins, paired diff vs pilot."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = _P.results_dir(__file__)
sys.path.insert(0, str(_P.REPO))
from src.candidates import subset_cohesion
from src.config import ROUNDS
from src.data import get_splits, load_all
from src.evaluate import paired_diff
from src.pipeline import CAND_DIR, _play_worker, cand_key, n_samples, train_fit_pids
from src.scorer import GroupScorer, featurize
from src.subsets import sid
CFG, POLS = ROUNDS[1], ("P1_greedy", "P2_map", "P3_lookahead")


def feats(pids, P, model):
    out = []
    for pid in pids:
        raw = json.loads((CAND_DIR / cand_key(CFG) / f"{pid}.json").read_text())
        if model:
            raw = {**raw, "sim": json.loads((HERE / "sim" / model / f"{pid}.json").read_text())}
        out.append(featurize(P[pid], raw, n_samples(CFG), CFG["n_embed"]))
    return out


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen3-embedding_0.6b"
    P, S = load_all(), get_splits()
    tp, res, games = train_fit_pids(CFG["train_fit_n"]), {}, {}
    for name, m in (("pilot", None), (model, model)):
        tr, dv = feats(tp, P, m), feats(S["dev"], P, m)
        emb_rec = np.mean([[ (f.emb_mean > f.emb_mean[sid(t)]).sum() < 100 for t in f.puzzle.groups] for f in dv], 0)
        sc = GroupScorer().fit(tr)
        jobs = [(pol, f.puzzle, sc.group_probs(f), f.emb_mean, CFG) for f in dv for pol in POLS]
        g = {}
        with ProcessPoolExecutor(4) as ex:
            for pol, pid, gm in ex.map(_play_worker, jobs, chunksize=2):
                g.setdefault(pol, {})[pid] = gm
        games[name] = g
        rec = np.mean([[sid(t) in set(int(i) for i in f.ids) for t in f.puzzle.groups] for f in dv], 0)
        res[name] = {"emb_only_recall_top100": emb_rec.round(3).tolist(), "pipeline_recall": rec.round(3).tolist(),
                     "win": {pol: float(np.mean([x["won"] for x in g[pol].values()])) for pol in POLS}}
        print(name, res[name], flush=True)
    res["diff"] = {pol: paired_diff(games[model][pol], games["pilot"][pol], S["dev"]) for pol in POLS}
    (HERE / f"result_{model}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["diff"], default=float))


if __name__ == "__main__":
    main()
