"""Wordplay generator 1: fill-in compounds ("___ BALL", "FIRE ___").

An anchor A proposes board words w for which A+w or w+A is a real word (closed compound, from
wordfreq's top-N English list). Anchors that fit >= 4 board words propose every 4-subset of them.

  python gen_compound.py     # recall on the train split (300 puzzles; train only)
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from wordfreq import top_n_list, zipf_frequency

VOCAB_N, MIN_ZIPF, MAX_FIT = 200_000, 1.5, 7
_V = None


def vocab():
    global _V
    if _V is None:
        _V = {w for w in top_n_list("en", VOCAB_N) if re.fullmatch(r"[a-z]+", w)}
    return _V


def norm(w):
    return re.sub(r"[^a-z]", "", w.lower())


def compounds(words):
    """-> list of (frozenset of board indices, anchor, side, score), one per 4-subset."""
    V = vocab()
    anchors = defaultdict(dict)  # (anchor, side) -> {board index: zipf of compound}
    for i, w in enumerate(words):
        w = norm(w)
        n = len(w)
        for v in V:                      # v = A + w  or  v = w + A
            if len(v) <= n + 1:
                continue
            if v.endswith(w):
                anchors[(v[:-n], "pre")][i] = zipf_frequency(v, "en")
            if v.startswith(w):
                anchors[(v[n:], "post")][i] = zipf_frequency(v, "en")
    out = []
    for (a, side), hits in anchors.items():
        hits = {i: z for i, z in hits.items() if z >= MIN_ZIPF}
        if len(a) < 2 or a not in V or not (4 <= len(hits) <= MAX_FIT):
            continue
        for combo in itertools.combinations(sorted(hits), 4):
            out.append((frozenset(combo), a, side, min(hits[i] for i in combo) + zipf_frequency(a, "en") / 4))
    return out


def main():
    sys.path.insert(0, str(_P.REPO))
    from src.data import get_splits, load_all
    P, S = load_all(), get_splits()
    pids = S["train"]
    hit, n_c, rec = [0] * 4, [], []
    for pid in pids:
        p = P[pid]
        c = compounds(p.words)
        groups = {g for g, *_ in c}
        n_c.append(len(groups))
        for l, t in enumerate(p.groups):
            ok = frozenset(t) in groups
            hit[l] += ok
            if ok and l == 3:
                rec.append((p.titles[3], next(a + ("+" if s == "pre" else "-") for g, a, s, _ in c if g == frozenset(t))))
    n = len(pids)
    res = {"n": n, "recall_by_level": [h / n for h in hit], "cands_median": sorted(n_c)[n // 2],
           "cands_mean": sum(n_c) / n, "purple_recovered_examples": rec[:40]}
    print(json.dumps({k: v for k, v in res.items() if k != "purple_recovered_examples"}))
    for t, a in rec[:25]:
        print("  ", t, "<-", a)
    _P.results_dir(__file__).joinpath("compound_train.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
