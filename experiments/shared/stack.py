"""Shared builder for the "stacked" setting: k LLM samples per prompt (from the 9+9 sample files)
plus the code wordplay generators' candidates, with two wordplay feature columns.
Used by 05_dimensions/checker/verify.py (to pick which candidates to check) and 02_two_hurdles/stack_eval.py."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json
from dataclasses import replace
from pathlib import Path
import numpy as np

from samples_to_wins import CFG, P, S, SAMP, load_samples  # noqa: F401
from src.pipeline import CAND_DIR, cand_key, train_fit_pids
from src.scorer import featurize
from src.subsets import sid

WP = (_P.RESULTS / "05_dimensions/wordplay_code")
SPLITS = {  # name -> (pids, sample file, wordplay split)
    "trainfit": (lambda: train_fit_pids(CFG["train_fit_n"]), "llama3.1-8b_trainfit_s0-8.jsonl", "train"),
    "dev": (lambda: S["dev"], "llama3.1-8b_dev_s0-8.jsonl", "dev"),
    "test": (lambda: S["test"], "llama3.1-8b_test_s0-8.jsonl", "test"),
    "extra": (lambda: S["extra"], "llama3.1-8b_extra_s0-8.jsonl", "extra"),
}


def wp_cands(wsplit):
    d = json.loads((WP / f"wordplay_{wsplit}.json").read_text())["cands"]
    return {pid: {sid(tuple(g)): (1.0 if lab.startswith("compound") else 0.5) for g, lab in c} for pid, c in d.items()}


def feats(split, k=9, wordplay=True):
    pids_fn, sfile, wsplit = SPLITS[split]
    pids = pids_fn()
    smp = load_samples(SAMP / sfile)
    wp = wp_cands(wsplit) if wordplay else {}
    out = []
    for pid in pids:
        raw = json.loads((CAND_DIR / cand_key(CFG) / f"{pid}.json").read_text())
        ss = [smp[(pid, v, s)] for v in ("suggest_v3b", "suggest_v3c") for s in range(k)]
        f = featurize(P[pid], {"samples": ss, "sim": raw["sim"]}, 2 * k, CFG["n_embed"], extra_ids=list(wp.get(pid, {})))
        w = wp.get(pid, {})
        col = np.array([[float(int(i) in w), w.get(int(i), 0.0)] for i in f.ids]).reshape(len(f.ids), 2)
        out.append(replace(f, X=np.hstack([f.X, col])))
    return out
