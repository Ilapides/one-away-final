"""Evaluate candidates C and E on dev (CPU) against the baseline, same refit (train-fit only) and players.
  step3.py C   reasoning check on close calls: features = checked, "no link", other board words that fit
  step3.py E   assume-and-split: induced groups added as candidates; features = split support, induced votes
Writes data/C_*.json / data/E_*.json."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from dataclasses import replace
import numpy as np
from common import (DP, MASKS, N_SUBSETS, PLAYERS, TP, GroupScorer, base_feats, play_all, save, sid, summarise)
from analyze import fitting_words
from step1 import base_games, all_subset_probs
from pathlib import Path

HERE = _P.results_dir(__file__)
FTR, FDV = base_feats()
BG = base_games()


def jl(name):
    p = HERE / "out" / name
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def gpu_stats(recs):
    done = [r for r in recs if "secs" in r]
    return {"model_calls_recorded": len(done), "skipped_by_deadline": sum("skipped" in r for r in recs),
            "errors": sum("error" in r for r in recs)}


# ---------------------------------------------------------------- C
def run_C():
    ans = {(r["pid"], r["sid"]): r for sp in ("trainfit", "dev") for r in jl(f"C_{sp}.jsonl") if "connection" in r}

    def add(feats):
        out = []
        for f in feats:
            board, rows = list(f.puzzle.words), []
            for s in f.ids:
                r = ans.get((f.puzzle.pid, int(s)))
                if r is None:
                    rows.append([0, 0, 0]); continue
                own = {b for b in range(16) if MASKS[s] >> b & 1}
                nolink = float(r["connection"].strip().lower() in ("none", "no", "", "n/a"))
                rows.append([1, nolink, min(len(fitting_words(r["fits"], board) - own), 6)])
            out.append(replace(f, X=np.hstack([f.X, np.array(rows, float).reshape(len(f.ids), 3)])))
        return out
    tr, dv = add(FTR), add(FDV)
    sc = GroupScorer().fit(tr)
    g = play_all([(pl, f.puzzle, sc.group_probs(f), f.emb_mean, None, {}) for f in dv for pl in PLAYERS])
    rt, rd = jl("C_trainfit.jsonl"), jl("C_dev.jsonl")
    save("C_reasoning_check_close_calls", summarise("C_reasoning_check_close_calls", g, BG, dv, {
        "cap_checks_per_puzzle": 2, "gpu": {"trainfit": gpu_stats(rt), "dev": gpu_stats(rd)},
        "checked_groups_that_are_true": {"dev": int(sum(1 for r in rd if "connection" in r and
                                                         any(sid(t) == r["sid"] for f in FDV if f.puzzle.pid == r["pid"] for t in f.puzzle.groups)))},
        "note": "qwen3:14b with thinking, same prompt as the earlier reasoning checker; both groups of the highest-scoring contested "
                "pair per puzzle (cap cut from 4 to 2 to fit the 5-hour budget)."}))


# ---------------------------------------------------------------- E
def crossfit_probs(feats, k=5):
    """Baseline-scorer probabilities for every subset of each puzzle, out of fold for train-fit."""
    out = {}
    idx = np.arange(len(feats))
    for fold in range(k):
        te = idx[idx % k == fold]
        sc = GroupScorer().fit([feats[i] for i in idx if i % k != fold])
        for i in te:
            out[feats[i].puzzle.pid] = all_subset_probs(feats[i], sc)
    return out


def induced(recs, f):
    """valid induced splits for one puzzle: {assumed sid: [3 induced sids]}"""
    words = [w.upper() for w in f.puzzle.words]
    res = {}
    for r in recs:
        if r.get("pid") != f.puzzle.pid or "groups" not in r:
            continue
        own = {b for b in range(16) if MASKS[r["sid"]] >> b & 1}
        rest = set(range(16)) - own
        gs = []
        for g in r["groups"]:
            ix = [words.index(w) for w in g if w in words]
            if len(set(ix)) == 4 and set(ix) <= rest:
                gs.append(sid(tuple(sorted(ix))))
        if len(gs) == 3 and len({b for s in gs for b in range(16) if MASKS[s] >> b & 1}) == 12:
            res[r["sid"]] = gs
    return res


def run_E():
    from step1 import all_subset_probs as asp  # noqa: F401
    sc_full = GroupScorer().fit(FTR)
    prob_tr = crossfit_probs(FTR)
    prob_dv = {f.puzzle.pid: all_subset_probs(f, sc_full) for f in FDV}
    stats = {}

    def build(feats, recs, probs, tag):
        out, n_valid, n_new, n_new_true = [], 0, 0, 0
        for f in feats:
            sp = induced(recs, f)
            n_valid += len(sp)
            pr = probs[f.puzzle.pid]
            votes = {}
            for gs in sp.values():
                for s in gs:
                    votes[s] = votes.get(s, 0) + 1
            cand = set(int(i) for i in f.ids)
            new = sorted(s for s in votes if s not in cand)
            truth = {sid(t) for t in f.puzzle.groups}
            n_new += len(new); n_new_true += sum(s in truth for s in new)
            # rows for the new candidates: the non-candidate features featurize() would give them
            if new:
                allp_rows = new_rows(f, new)
                ids = np.concatenate([f.ids, np.array(new, dtype=np.int64)])
                X = np.vstack([f.X, allp_rows])
                y = np.concatenate([f.y, np.array([int(s in truth) for s in new])])
            else:
                ids, X, y = f.ids, f.X, f.y
            extra = np.array([[np.mean([pr[s] for s in sp[int(i)]]) if int(i) in sp else 0.0,
                               float(int(i) in sp), votes.get(int(i), 0) / 10] for i in ids])
            out.append(replace(f, ids=ids, X=np.hstack([X, extra]), y=y))
        stats[tag] = {"valid_splits": n_valid, "new_candidates": n_new, "new_candidates_true": n_new_true}
        return out

    tr = build(FTR, jl("E_trainfit.jsonl"), prob_tr, "trainfit")
    dv = build(FDV, jl("E_dev.jsonl"), prob_dv, "dev")
    sc = GroupScorer().fit(tr)
    g = play_all([(pl, f.puzzle, sc.group_probs(f), f.emb_mean, None, {}) for f in dv for pl in PLAYERS])
    rt, rd = jl("E_trainfit.jsonl"), jl("E_dev.jsonl")
    save("E_assume_and_split", summarise("E_assume_and_split", g, BG, dv, {
        "split_stats": stats, "gpu": {"trainfit": gpu_stats(rt), "dev": gpu_stats(rd)},
        "gpu_seconds_sum_of_call_latencies": float(sum(r.get("secs", 0) for r in rt + rd)),
        "note": "llama3.1:8b; for each of the baseline scorer's top 10 candidates, split the other 12 words into three named "
                "groups. Valid splits only (three groups of four covering the 12). Features: mean baseline probability of the "
                "induced groups (out of fold on train-fit), has a valid split, induced votes / 10."}))


def new_rows(f, new):
    from step1 import SC as _  # noqa: F401
    cs, ids = f.cands, f.ids
    llm_ids = np.array(sorted(cs.llm_votes), dtype=np.int64)
    pct = np.argsort(np.argsort(-f.emb_mean)) / N_SUBSETS
    rows = []
    for i in new:
        ov_all = np.bitwise_count(MASKS[ids] & MASKS[i]) == 3
        ov_llm = (np.bitwise_count(MASKS[llm_ids] & MASKS[i]) == 3) if len(llm_ids) else np.zeros(0, bool)
        rows.append([0.0, np.log1p(cs.llm_mentions.get(i, 0)), 0.0, f.emb_mean[i], f.emb_min[i], pct[i], 0.0, 0.0, 0.0,
                     float(ov_all.sum()), float(sum(cs.llm_votes[j] for j in llm_ids[ov_llm])) / 36, 0.0, 0.0])
    return np.array(rows)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        {"C": run_C, "E": run_E}[k]()
