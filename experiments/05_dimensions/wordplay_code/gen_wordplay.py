"""Wordplay generators in code. Each proposes 4-word groups from a rule:

  compound   closed compounds (football) from wordfreq PLUS two-word phrases (golf ball) from
             WordNet multiword entries: anchor A fits board word w if A+w / w+A / "A w" / "w A" exists
  hidden     board words that start with, end with, or contain the same real word (>= 3 letters,
             not the whole word): e.g. hidden animals share no single word, so this only finds
             "starts with the same word" types; category-level hidden words need a category list
  homophone  board words that sound like another common English word (CMU dictionary); proposes
             groups among words that have one (a "sounds like" purple)
  anagram    board words that are anagrams of another common word
An anchor that fits 4-MAX_FIT board words proposes all its 4-subsets.

  python gen_wordplay.py train|dev
Reports recall by colour, by purple type (purple_types.classify) and candidates per board, per
generator and combined, and writes wordplay_{split}.json (candidates for later scorer use).
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import itertools, json, re, sys
from collections import defaultdict
from pathlib import Path

import pronouncing
from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency

from gen_compound import vocab

HERE = _P.results_dir(__file__)
MAX_FIT, MIN_ZIPF = 7, 2.5
AFFIX = {"ing", "ings", "ers", "est", "ness", "less", "ful", "ous", "ish", "able", "ment", "tion", "ion", "ity", "ive", "ism", "ist", "ize", "ise", "ally", "ted", "ble", "ies", "ely"}


def norm(w):
    return re.sub(r"[^a-z]", "", w.lower())


_PH = None


def phrases():
    """two-word phrases: (first, second) from WordNet multiword lemmas"""
    global _PH
    if _PH is None:
        _PH = set()
        for l in wn.all_lemma_names():
            parts = l.split("_")
            if len(parts) == 2 and all(re.fullmatch(r"[a-z]+", p) for p in parts):
                _PH.add(tuple(parts))
    return _PH


def groups_from(anchors, label):
    out = {}
    for key, hits in anchors.items():
        if 4 <= len(hits) <= MAX_FIT:
            for c in itertools.combinations(sorted(hits), 4):
                out.setdefault(frozenset(c), f"{label}:{key}")
    return out


_SPLIT = None


def splits():
    """closed compounds v = a + b with a, b both common words: -> (by_second, by_first)"""
    global _SPLIT
    if _SPLIT is None:
        V = vocab()
        common = {w for w in V if len(w) >= 3 and zipf_frequency(w, "en") >= 3.0}
        by2, by1 = defaultdict(set), defaultdict(set)
        for v in V:
            if len(v) < 6 or zipf_frequency(v, "en") < 1.5:
                continue
            for k in range(3, len(v) - 2):
                a, b = v[:k], v[k:]
                if a in common and b in common and a not in AFFIX and b not in AFFIX:
                    by2[b].add(a); by1[a].add(b)
        for a, b in phrases():
            if zipf_frequency(a, "en") >= 3.0 and zipf_frequency(b, "en") >= 3.0:
                by2[b].add(a); by1[a].add(b)
        _SPLIT = (by2, by1)
    return _SPLIT


def gen_compound(words):
    by2, by1 = splits()
    anchors = defaultdict(set)
    for i, w in enumerate(words):
        w = norm(w)
        for a in by2.get(w, ()):
            anchors[("pre", a)].add(i)      # a + w  (e.g. foot + ball)
        for b in by1.get(w, ()):
            anchors[("post", b)].add(i)     # w + b  (e.g. ball + park)
    return groups_from({f"{s}_{a}": h for (s, a), h in anchors.items()}, "compound")


def gen_hidden(words):
    V = vocab()
    anchors = defaultdict(set)
    for i, w in enumerate(words):
        w = norm(w)
        for a in range(len(w)):
            for b in range(a + 3, len(w) + 1):
                s = w[a:b]
                if s != w and len(s) >= 3 and s in V and zipf_frequency(s, "en") >= 3.5:
                    kind = "starts" if a == 0 else ("ends" if b == len(w) else "contains")
                    anchors[(kind, s)].add(i)
    return groups_from({f"{k}_{s}": h for (k, s), h in anchors.items()}, "hidden")


def _homophones(w):
    out = set()
    for p in pronouncing.phones_for_word(w):
        for o in pronouncing.search("^" + p + "$"):
            o = norm(o)
            if o != w and zipf_frequency(o, "en") >= MIN_ZIPF:
                out.add(o)
    return out


def gen_homophone(words):
    has = {i for i, w in enumerate(words) if _homophones(norm(w))}
    return groups_from({"has_homophone": has}, "homophone")


def gen_anagram(words):
    V = vocab()
    key = defaultdict(set)
    for v in V:
        if 3 <= len(v) <= 10 and zipf_frequency(v, "en") >= 3.0:
            key["".join(sorted(v))].add(v)
    has = {i for i, w in enumerate(words) if len(key.get("".join(sorted(norm(w))), set()) - {norm(w)}) > 0}
    return groups_from({"has_anagram": has}, "anagram")


GENS = {"compound": gen_compound, "hidden": gen_hidden, "homophone": gen_homophone, "anagram": gen_anagram}


def main(split):
    sys.path.insert(0, str(_P.REPO))
    sys.path.insert(0, str((_P.EXP / "shared")))
    from src.data import get_splits, load_all
    from purple_types import classify
    P, S = load_all(), get_splits()
    assert split in ("train", "dev", "test", "extra")
    pids = S[split]
    stats = {g: {"hit": [0] * 4, "cands": 0, "purple_types": defaultdict(int)} for g in [*GENS, "all"]}
    ptype_total = defaultdict(int)
    store = {}
    for pid in pids:
        p = P[pid]
        words = list(p.words)
        per = {g: fn(words) for g, fn in GENS.items()}
        allg = {}
        for d in per.values():
            for k, v in d.items():
                allg.setdefault(k, v)
        per["all"] = allg
        store[pid] = [[sorted(k), v] for k, v in allg.items()]
        ptype_total[classify(p.titles[3])] += 1
        for g, d in per.items():
            stats[g]["cands"] += len(d)
            for l, t in enumerate(p.groups):
                if frozenset(t) in d:
                    stats[g]["hit"][l] += 1
                    if l == 3:
                        stats[g]["purple_types"][classify(p.titles[3])] += 1
    n = len(pids)
    res = {g: {"recall_by_colour": [round(h / n, 3) for h in s["hit"]], "cands_per_board": round(s["cands"] / n, 1),
               "purple_found_by_type": dict(s["purple_types"])} for g, s in stats.items()}
    res["purple_type_totals"] = dict(ptype_total)
    print(json.dumps(res, indent=1))
    (HERE / f"wordplay_{split}.json").write_text(json.dumps({"summary": res, "cands": store}))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "train")
