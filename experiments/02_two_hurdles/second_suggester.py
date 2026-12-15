"""Does a second suggester model help more than more samples of the first? (CPU, dev)
Candidate sets built from llama3.1:8b and qwen2.5:14b samples (both prompts, seeds 0..k-1 each),
scorer refit on train-fit at the same mixture, P1/P2/P3 on dev. Equal-budget comparison:
  8B 6+6            vs  8B 3+3 + 14B 3+3        (12 samples each)
  8B 9+9            vs  8B 9+9 + 14B 9+9        (does adding the 14B help at the top end?)"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = _P.results_dir(__file__)
sys.path.insert(0, str(HERE))
from samples_to_wins import CFG, P, POLS, S, SAMP, load_samples  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.pipeline import CAND_DIR, _play_worker, cand_key, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer, featurize  # noqa: E402
from src.subsets import sid  # noqa: E402

L = {"trainfit": load_samples(SAMP / "llama3.1-8b_trainfit_s0-8.jsonl"), "dev": load_samples(SAMP / "llama3.1-8b_dev_s0-8.jsonl")}
CONTROL = all((SAMP / f"llama3.1-8b_{s}_s9-17.jsonl").exists() for s in ("trainfit", "dev"))
if CONTROL:  # 8B seeds 9-17: the equal-budget control for 8B 9+9 + 14B 9+9
    for s in ("trainfit", "dev"):
        L[s].update(load_samples(SAMP / f"llama3.1-8b_{s}_s9-17.jsonl"))
Q = {"trainfit": load_samples(SAMP / "qwen2.5-14b_trainfit_s0-8.jsonl"), "dev": load_samples(SAMP / "qwen2.5-14b_dev_s0-8.jsonl")}
PROMPTS = ("suggest_v3b", "suggest_v3c")


def feats(split, pids, k8, k14):
    out = []
    for pid in pids:
        raw = json.loads((CAND_DIR / cand_key(CFG) / f"{pid}.json").read_text())
        smp = [L[split][(pid, v, s)] for v in PROMPTS for s in range(k8)] + \
              [Q[split].get((pid, v, s), []) for v in PROMPTS for s in range(k14)]
        out.append(featurize(P[pid], {"samples": smp, "sim": raw["sim"]}, len(smp), CFG["n_embed"]))
    return out


def main():
    tp, dp = train_fit_pids(CFG["train_fit_n"]), S["dev"]
    settings = {"8B 3+3": (3, 0), "8B 6+6": (6, 0), "8B 3+3 + 14B 3+3": (3, 3), "8B 9+9": (9, 0), "8B 9+9 + 14B 9+9": (9, 9)}
    if CONTROL:
        settings["8B 18+18"] = (18, 0)
    res, games = {}, {}
    for name, (a, b) in settings.items():
        sc = GroupScorer().fit(feats("trainfit", tp, a, b))
        dv = feats("dev", dp, a, b)
        jobs = [(pol, f.puzzle, sc.group_probs(f), f.emb_mean, CFG) for f in dv for pol in POLS]
        g = {}
        with ProcessPoolExecutor(4) as ex:
            for pol, pid, gm in ex.map(_play_worker, jobs, chunksize=2):
                g.setdefault(pol, {})[pid] = gm
        games[name] = g
        rec = np.mean([[sid(t) in set(int(i) for i in f.ids) for t in f.puzzle.groups] for f in dv], 0)
        res[name] = {"recall_by_colour": rec.round(3).tolist(), "recall": float(rec.mean()), "cands": float(np.mean([len(f.ids) for f in dv])),
                     "win": {pol: float(np.mean([g[pol][p]["won"] for p in dp])) for pol in POLS}}
        print(name, res[name], flush=True)
    pairs = [("8B 3+3 + 14B 3+3", "8B 6+6"), ("8B 9+9 + 14B 9+9", "8B 9+9"), ("8B 6+6", "8B 3+3")]
    if CONTROL:
        pairs += [("8B 9+9 + 14B 9+9", "8B 18+18"), ("8B 18+18", "8B 9+9")]
    res["diffs"] = {f"{a} vs {b} {pol}": paired_diff(games[a][pol], games[b][pol], dp) for a, b in pairs for pol in POLS}
    (HERE / "second_suggester.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["diffs"], default=float))


if __name__ == "__main__":
    main()
