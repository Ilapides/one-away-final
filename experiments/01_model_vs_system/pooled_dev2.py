"""Replication: samples -> wins on the 350 held-out puzzles, using two independent 3+3 draws:
the pilot's cached samples and the fresh rerun's samples (same seeds, different outputs).
  k=3  pilot samples only, scorer fit on train-fit at 3+3 (reproduces committed games)
  k=6  pilot + fresh samples (6+6), scorer fit on train-fit seeds 0-5 (6+6)
CPU only. Writes pooled_dev2.json.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from samples_to_wins import CFG, P, POLS, S, SAMP, feats_at, load_samples  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.pipeline import _play_worker, cand_key, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer, featurize  # noqa: E402
from src.subsets import sid  # noqa: E402

PILOT = (_P.REPO / "cache/candidates") / cand_key(CFG)
FRESH = (_P.REPO / "cache_replication/cache/candidates") / cand_key(CFG)


def feats_pooled(pids, pooled):
    out = []
    for pid in pids:
        a = json.loads((PILOT / f"{pid}.json").read_text())
        smp = a["samples"]
        if pooled:
            b = json.loads((FRESH / f"{pid}.json").read_text())
            smp = a["samples"][:3] + b["samples"][:3] + a["samples"][3:] + b["samples"][3:]
        smp = [[(tuple(g), c) for g, c in s] for s in smp]
        out.append(featurize(P[pid], {"samples": smp, "sim": a["sim"]}, len(smp), CFG["n_embed"]))
    return out


def play(feats, scorer):
    jobs = [(pol, f.puzzle, scorer.group_probs(f), f.emb_mean, CFG) for f in feats for pol in POLS]
    g = {}
    with ProcessPoolExecutor(4) as ex:
        for pol, pid, gm in ex.map(_play_worker, jobs, chunksize=4):
            g.setdefault(pol, {})[pid] = gm
    return g


def main():
    pids = S["test"] + S["extra"]
    train_s = load_samples(SAMP / "llama3.1-8b_trainfit_s0-8.jsonl")
    tp = train_fit_pids(CFG["train_fit_n"])
    res, games = {}, {}
    for k, pooled in ((3, False), (6, True)):
        scorer = GroupScorer().fit(feats_at(tp, train_s, k))
        fs = feats_pooled(pids, pooled)
        games[k] = play(fs, scorer)
        rec = np.mean([[sid(t) in set(int(i) for i in f.ids) for t in f.puzzle.groups] for f in fs], 0)
        res[k] = {"win": {pol: float(np.mean([games[k][pol][p]["won"] for p in pids])) for pol in POLS},
                  "recall_by_level": rec.tolist(), "cands_per_board": float(np.mean([len(f.ids) for f in fs])),
                  "all4": float(np.mean([all(sid(t) in set(int(i) for i in f.ids) for t in f.puzzle.groups) for f in fs]))}
        print(k, res[k], flush=True)
    repro = {}
    for pol in POLS:
        com = {}
        for sp in ("test", "extra"):
            for f in ((_P.REPO / "results/round1") / sp / pol).glob("*.json"):
                com[f.stem] = json.loads(f.read_text())["won"]
        repro[pol] = float(np.mean([com[p] == games[3][pol][p]["won"] for p in pids]))
    out = {"n": len(pids), "per_k": res, "repro_k3_vs_committed": repro,
           "diffs": {f"{pol} 6+6 - 3+3": paired_diff(games[6][pol], games[3][pol], pids) for pol in POLS}}
    _P.results_dir(__file__).joinpath("pooled_dev2.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "per_k"}, indent=1, default=float))


if __name__ == "__main__":
    main()
