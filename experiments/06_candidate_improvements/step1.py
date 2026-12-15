"""CPU part of the screen (cached outputs, no new model calls), dev only.
  baseline : the current solver (see common.py)
  A        : swap candidates after "one away"
  B        : five-fit flag from cached 14B checker answers
  C0       : contested pairs among the scorer's top 10
  D0       : letter-operation recall check
Usage: step1.py [baseline A B C0 D0]   (default: all). Writes data/<run>.json.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import itertools, json, sys
from dataclasses import replace
import numpy as np
from common import (CORRECT, DP, MASKS, N_SUBSETS, ONE_AWAY, PLAYERS, RUNS, Belief, GroupScorer, base_feats,
                    get_space, play_all, recall, save, sid, summarise)
from analyze import fitting_words

# ---------------------------------------------------------------- shared
FTR, FDV = base_feats()
SC = GroupScorer().fit(FTR)


def base_games():
    p = (_P.RESULTS / "06_candidate_improvements") / "data" / "_baseline_games.json"
    if p.exists():
        return json.loads(p.read_text())
    g = play_all([(pl, f.puzzle, SC.group_probs(f), f.emb_mean, None, {}) for f in FDV for pl in PLAYERS])
    p.write_text(json.dumps(g))
    return g


# ---------------------------------------------------------------- A: swaps after one away
def all_subset_probs(f, scorer):
    """Existing scorer applied to every non-candidate subset, with the features featurize() would give it
    (no votes, not in the embedding list, real cohesion and overlap with the existing candidates)."""
    cs, ids = f.cands, f.ids
    llm_ids = np.array(sorted(cs.llm_votes), dtype=np.int64)
    n = 36
    pct = np.argsort(np.argsort(-f.emb_mean)) / N_SUBSETS
    cand = set(int(i) for i in ids)
    others = [i for i in range(N_SUBSETS) if i not in cand]
    rows = []
    for i in others:
        ov_all = np.bitwise_count(MASKS[ids] & MASKS[i]) == 3
        ov_llm = (np.bitwise_count(MASKS[llm_ids] & MASKS[i]) == 3) if len(llm_ids) else np.zeros(0, bool)
        rows.append([0.0, np.log1p(cs.llm_mentions.get(i, 0)), 0.0, f.emb_mean[i], f.emb_min[i], pct[i], 0.0, 0.0, 0.0,
                     float(ov_all.sum()), float(sum(cs.llm_votes[j] for j in llm_ids[ov_llm])) / n, 0.0, 0.0])
    X = np.array(rows).reshape(len(others), -1)
    assert X.shape[1] == f.X.shape[1], (X.shape, f.X.shape)
    out = scorer.group_probs(f)
    out[others] = np.clip(scorer.model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return out


class Swap:
    """After 'one away' on G, give every group G - {w} + {v} (v an unsolved word outside G) its scorer
    probability instead of the flat fallback, rebuild the belief and replay all feedback so far."""

    def __init__(self, *a, allp=None, cands=None, **k):
        super().__init__(*a, **k)
        self.allp, self.base, self._cands = allp, self.probs, cands or set()

    def start(self, state):
        self.probs = self.base.copy()
        super().start(state)
        self.seen, self.stats = [], {"swaps_added": 0, "true_swap_added": 0}

    def observe(self, state, g, fb):
        self.seen.append((g, fb))
        super().observe(state, g, fb)
        if fb != ONE_AWAY:
            return
        G = set(int(b) for b in range(16) if MASKS[g] >> b & 1)
        out = [w for w in state.remaining_words if w not in G]
        truth = {sid(t) for t in state.puzzle.groups}
        changed = False
        for w in G:
            for v in out:
                s = sid(tuple(sorted((G - {w}) | {v})))
                if s not in self._cands and self.probs[s] == self.base[s]:
                    self.probs[s] = self.allp[s]; changed = True
                    self.stats["swaps_added"] += 1; self.stats["true_swap_added"] += int(s in truth)
        if changed:
            self.belief = Belief(get_space(16), self.probs)
            for gg, ff in self.seen:
                self.belief.update(gg, ff)


def run_A(bg):
    jobs = []
    for f in FDV:
        allp = all_subset_probs(f, SC)
        jobs += [(pl, f.puzzle, SC.group_probs(f), f.emb_mean, Swap, {"allp": allp, "cands": set(int(i) for i in f.ids)})
                 for pl in PLAYERS]
    g = play_all(jobs)
    st = {pl: {k: int(sum(g[pl][p]["extra"].get(k, 0) for p in DP)) for k in ("swaps_added", "true_swap_added")} for pl in PLAYERS}
    oa = {pl: int(sum(sum(h["feedback"] == ONE_AWAY for h in g[pl][p]["history"]) for p in DP)) for pl in PLAYERS}
    save("A_swap_after_one_away", summarise("A_swap_after_one_away", g, bg, FDV, {
        "fallback_probability_eps": SC.eps,
        "note": "Non-candidates normally get one flat probability eps; A replaces it with the scorer's own "
                "estimate for the 3-of-4 swaps of a one-away guess. Recall at the start of the game is unchanged.",
        "one_away_feedbacks": oa, "swap_stats": st, "gpu_seconds": 0, "model_calls": 0}))


# ---------------------------------------------------------------- B: five-fit flag
def verdicts(split, sufs):
    v = {}
    for suf in sufs:
        f = (_P.RESULTS / "05_dimensions/checker") / "out" / f"qwen2.5-14b_{split}{suf}.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if "error" not in r:
                    v[(r["pid"], r["sid"])] = r
    return v


def add_fit(feats, vd):
    out, cov = [], []
    for f in feats:
        board, rows = list(f.puzzle.words), []
        top = set(np.argsort(-SC.predict(f))[:30]) if f.X.shape[1] == FTR[0].X.shape[1] else set()
        for k, s in enumerate(f.ids):
            r = vd.get((f.puzzle.pid, int(s)))
            if k in top:
                cov.append(r is not None)
            if r is None:
                rows.append([0, 0, 0]); continue
            own = {b for b in range(16) if MASKS[s] >> b & 1}
            n = min(len(fitting_words(r["fits"], board) - own), 6)
            rows.append([1, n, float(n >= 1)])
        out.append(replace(f, X=np.hstack([f.X, np.array(rows, float).reshape(len(f.ids), 3)])))
    return out, float(np.mean(cov)) if cov else None


def run_B(bg):
    tr, cov_t = add_fit(FTR, verdicts("trainfit", ("", "_stack", "_mix")))
    dv, cov_d = add_fit(FDV, verdicts("dev", ("", "_stack")))
    sc = GroupScorer().fit(tr)
    g = play_all([(pl, f.puzzle, sc.group_probs(f), f.emb_mean, None, {}) for f in dv for pl in PLAYERS])
    save("B_five_fit_flag", summarise("B_five_fit_flag", g, bg, dv, {
        "features": ["has a checker answer", "other board words the checker says fit (capped at 6)", "flag: >= 1 other fits"],
        "checker_coverage_of_top30": {"trainfit": cov_t, "dev": cov_d},
        "note": "Cached qwen2.5:14b checker answers only. Dev answers exist for the top 20 of the old solver and the "
                "top 30 of the 8B-only stack, not for this baseline's own top 30, so dev coverage is lower than train-fit.",
        "gpu_seconds": 0, "model_calls": 0}))


# ---------------------------------------------------------------- C0: contested pairs
def run_C0():
    per = {}
    for f in FDV:
        pr = SC.predict(f)
        top = f.ids[np.argsort(-pr)[:10]]
        pairs = [(a, b) for a, b in itertools.combinations(top, 2) if np.bitwise_count(MASKS[a] & MASKS[b]) == 3]
        truth = {sid(t) for t in f.puzzle.groups}
        per[f.puzzle.pid] = {"n": len(pairs), "with_a_true_group": sum((a in truth) or (b in truth) for a, b in pairs)}
    n = np.array([v["n"] for v in per.values()])
    save("C0_contested_pairs", {"run": "C0_contested_pairs", "n_puzzles": len(per),
        "pairs_per_puzzle": {"mean": float(n.mean()), "median": float(np.median(n)), "max": int(n.max()),
                             "share_with_0": float((n == 0).mean()), "share_with_ge4": float((n >= 4).mean()),
                             "histogram": {str(k): int((n == k).sum()) for k in range(int(n.max()) + 1)}},
        "pairs_involving_a_true_group": int(sum(v["with_a_true_group"] for v in per.values())),
        "total_pairs": int(n.sum()), "checks_if_capped_at_4": int(np.minimum(n, 4).sum()), "per_puzzle": per})


# ---------------------------------------------------------------- D0: letter operations
def run_D0():
    from wordfreq import zipf_frequency
    import pronouncing
    from src import llm
    from src.candidates import EMBED_MODEL, EMBED_PREFIX
    import hashlib
    ok = lambda w: len(w) >= 3 and zipf_frequency(w, "en") >= 2.5  # noqa: E731

    def homophones(w):
        out = set()
        for ph in pronouncing.phones_for_word(w)[:2]:
            out |= {x for x in pronouncing.search("^" + ph + "$") if x != w and "'" not in x}
        return {x for x in out if ok(x)}

    ops = {
        "drop_first": lambda w: {w[1:]} if ok(w[1:]) else set(),
        "drop_last": lambda w: {w[:-1]} if ok(w[:-1]) else set(),
        "reverse": lambda w: {w[::-1]} if w[::-1] != w and ok(w[::-1]) else set(),
        "hidden": lambda w: {w[i:j] for i in range(len(w)) for j in range(i + 3, len(w) + 1) if (i, j) != (0, len(w)) and ok(w[i:j])},
        "homophone": homophones,
    }

    def vec(w):
        key = hashlib.sha256(f"{EMBED_MODEL}|{EMBED_PREFIX}{w}".encode()).hexdigest()[:20]
        p = llm.EMB_CACHE_DIR / EMBED_MODEL.replace(":", "_") / f"{key}.json"
        if not p.exists():
            return None
        v = np.array(json.loads(p.read_text()));  return v / np.linalg.norm(v)

    upper, found, found_new, purple_new, missing_vec, total_tw = [], [], [], [], 0, 0
    detail = []
    for f in FDV:
        words = [w.lower().replace(" ", "") for w in f.puzzle.words]
        cands = set(int(i) for i in f.ids)
        for opn, op in ops.items():
            tw = [sorted(op(w)) for w in words]
            # one transformed word per board word: the one with a cached vector and highest frequency
            best = []
            for t in tw:
                vs = [(x, vec(x)) for x in sorted(t, key=lambda x: -zipf_frequency(x, "en"))]
                total_tw += len(vs); missing_vec += sum(v is None for _, v in vs)
                vs = [(x, v) for x, v in vs if v is not None]
                best.append(vs[0] if vs else None)
            idx = [i for i, b in enumerate(best) if b is not None]
            scored = []
            for q in itertools.combinations(idx, 4):
                V = np.array([best[i][1] for i in q])
                s = (V @ V.T)[np.triu_indices(4, 1)].mean()
                scored.append((s, q))
            scored.sort(reverse=True)
            top5 = {sid(q) for _, q in scored[:5]}
            for lvl, t in enumerate(f.puzzle.groups):
                g = sid(t)
                if all(tw[i] for i in t):
                    upper.append((f.puzzle.pid, opn, lvl))
                if g in top5:
                    found.append((f.puzzle.pid, opn, lvl))
                    if g not in cands:
                        found_new.append((f.puzzle.pid, opn, lvl)); purple_new.append(lvl == 3)
                        detail.append({"pid": f.puzzle.pid, "op": opn, "colour": lvl, "words": [f.puzzle.words[i] for i in t],
                                       "transformed": [best[i][0] for i in t]})
    uniq = lambda xs: len({(p, l) for p, _, l in xs})  # noqa: E731
    n_new = uniq(found_new)
    save("D0_letter_ops_recall", {"run": "D0_letter_ops_recall", "n_puzzles": len(FDV),
        "real_groups_all_4_words_transformable_by_one_op": uniq(upper),
        "real_groups_in_top5_4sets_of_an_op": uniq(found),
        "of_which_not_found_by_any_current_suggester": n_new,
        "purple_among_those": int(len({(p, l) for p, _, l in found_new if l == 3})),
        "go_for_gpu_part_D": n_new >= 3, "recovered": detail,
        "note": "Similarity uses cached nomic-embed-text vectors only (no new embedding calls); transformed words without a "
                "cached vector are skipped, so this is a lower bound.",
        "transformed_words_without_cached_vector": f"{missing_vec}/{total_tw}"})


if __name__ == "__main__":
    which = sys.argv[1:] or ["baseline", "A", "B", "C0", "D0"]
    bg = base_games()
    if "baseline" in which:
        save("baseline", summarise("baseline", bg, None, FDV, {
            "setting": "8B 9+9 + 14B 9+9 suggestions + code wordplay, no checker; scorer fit on 120 train-fit puzzles",
            "fallback_probability_eps": SC.eps}))
    if "A" in which: run_A(bg)
    if "B" in which: run_B(bg)
    if "C0" in which: run_C0()
    if "D0" in which: run_D0()
