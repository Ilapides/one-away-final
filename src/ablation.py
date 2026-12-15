"""Pre-round-1 suggester ablation on TRAIN puzzles only (never dev/test)."""
from __future__ import annotations

import json
import time

import numpy as np

from . import candidates as C
from . import llm
from .data import ROOT, get_splits, load_all
from .subsets import sid

OUT = ROOT / "results" / "suggester_ablation.json"
N_PUZZLES = 30

# name -> (prompt_version, n_samples, n_embed, fuzzy parse)
VARIANTS = {
    "base: v2 x3, N=30, exact parse": ("suggest_v2", 3, 30, False),
    "base + plural near-miss parse": ("suggest_v2", 3, 30, True),
    "(a1) 25-30 groups/sample x3": ("suggest_v3a", 3, 30, True),
    "(a2) v2 x6 samples": ("suggest_v2", 6, 30, True),
    "(b) every word in >=2 groups x3": ("suggest_v3b", 3, 30, True),
    "(c) categories first, then members x3": ("suggest_v3c", 3, 30, True),
    "(d) base, N=60": ("suggest_v2", 3, 60, True),
    "(d) base, N=100": ("suggest_v2", 3, 100, True),
    "(d) base, N=150": ("suggest_v2", 3, 150, True),
    "(d) base, N=200": ("suggest_v2", 3, 200, True),
}


def run(workers: int = 8, extra_variants: dict | None = None):
    variants = {**VARIANTS, **(extra_variants or {})}
    puzzles, splits = load_all(), get_splits()
    ps = [puzzles[pid] for pid in splits["train"][:N_PUZZLES]]
    # 1) all LLM calls, flattened over (puzzle, prompt, sample) so a parallel server stays busy
    jobs = sorted({(p.pid, pv, s, fz) for (pv, n, _, fz) in variants.values() for p in ps for s in range(n)})
    t0 = time.time()
    res = llm.parallel_map(lambda j: (j, C.llm_suggest_sample(puzzles[j[0]], j[2], prompt_version=j[1], fuzzy=j[3])),
                           jobs, workers=workers)
    samples = dict(res)
    print(f"[ablation] {len(jobs)} samples in {time.time() - t0:.0f}s", flush=True)
    sims = {p.pid: (lambda e: e @ e.T)(C.word_embeddings(p)) for p in ps}
    rows = {}
    for name, (pv, n, n_embed, fz) in variants.items():
        hits, llm_hits, all4, ncand, nllm, by_level = [], [], [], [], [], []
        for p in ps:
            ss = [samples[(p.pid, pv, s, fz)] for s in range(n)]
            emb_mean, _ = C.subset_cohesion(sims[p.pid])
            cs = C.build_candidates(p, ss, emb_mean, n_embed)
            r = C.recall(p, cs.ids)
            hits += r
            by_level.append(r)
            llm_hits += C.recall(p, cs.llm_votes)
            all4.append(all(r))
            ncand.append(len(cs.ids))
            nllm.append(len(cs.llm_votes))
        rows[name] = {"recall": float(np.mean(hits)), "llm_recall": float(np.mean(llm_hits)),
                      "by_level": np.mean(by_level, 0).round(3).tolist(), "all4": float(np.mean(all4)),
                      "cands": float(np.mean(ncand)), "llm_cands": float(np.mean(nllm)),
                      "llm_calls_per_puzzle": n * (2 if pv == "suggest_v3c" else 1)}
        print(f"{name:42s} recall {rows[name]['recall']:.3f}  llm {rows[name]['llm_recall']:.3f}  "
              f"levels {rows[name]['by_level']}  all4 {rows[name]['all4']:.2f}  cands {rows[name]['cands']:.0f}",
              flush=True)
    OUT.write_text(json.dumps({"puzzles": [p.pid for p in ps], "n_groups": 4 * len(ps), "rows": rows}, indent=1))
    return rows
