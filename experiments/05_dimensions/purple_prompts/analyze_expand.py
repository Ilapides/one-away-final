"""Hybrid compound finder: LLM lists phrases per board word (purple_prompts.py expand), code intersects.

For board word w and an LLM phrase containing w ("golf ball", "football", "ball park"), the anchor is
the phrase with w removed ("golf", "foot", "park"), plus which side it was on. Anchors shared by
>= 4 board words propose every 4-subset of them (capped at MAX_FIT words per anchor).
Recall on dev is compared with the LLM 9+9, embeddings and the lexicon compound generator.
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

HERE = _P.results_dir(__file__)
sys.path.insert(0, str(_P.REPO))
from src.data import load_all  # noqa: E402

MAX_FIT = 7


def norm(s):
    return re.sub(r"[^a-z ]", "", s.lower().replace("-", " ")).strip()


def anchors_for(word, phrases):
    w = norm(word).replace(" ", "")
    out = set()
    for ph in phrases:
        p = norm(ph)
        flat = p.replace(" ", "")
        if not w or w not in flat or flat == w:
            continue
        if flat.startswith(w):
            a, side = flat[len(w):], "post"
        elif flat.endswith(w):
            a, side = flat[: -len(w)], "pre"
        else:
            continue
        if len(a) >= 2:
            out.add((a, side))
    return out


def groups_for(words, phrase_map):
    by_anchor = defaultdict(set)
    for i, w in enumerate(words):
        for key in anchors_for(w, phrase_map.get(w, [])):
            by_anchor[key].add(i)
    gs = {}
    for key, idx in by_anchor.items():
        if 4 <= len(idx) <= MAX_FIT:
            for c in itertools.combinations(sorted(idx), 4):
                gs.setdefault(frozenset(c), key)
    return gs


def main(split="dev"):
    P = load_all()
    recs = [json.loads(l) for l in (HERE / "out" / f"expand_{split}.jsonl").read_text().splitlines()]
    pm = defaultdict(dict)
    salvaged = 0
    for r in recs:
        ph = r.get("phrases") or []
        if not ph and "word" in r:   # repetition loop truncated the JSON: recover the quoted strings
            tag = f"{r['pid']}_{r['word']}".replace("/", "_").replace(":", "_")
            for f in (HERE / "cache/llm/purple_expand_v1").glob(f"{tag}__s0__*.json"):
                ph = list(dict.fromkeys(re.findall(r'"([^"\n]{2,60})"', json.loads(f.read_text())["content"])))
                ph = [x for x in ph if x != "phrases"]
                salvaged += bool(ph)
        if "word" in r:
            pm[r["pid"]][r["word"]] = ph
    print("salvaged lists:", salvaged)
    rows = {(x["pid"], x["level"]): x for x in json.loads((HERE / "sampling_buckets.json").read_text())["rows"]} if split == "dev" else {}
    hit, new, ncand, ex = [0] * 4, [0] * 4, [], []
    for pid, m in pm.items():
        p = P[pid]
        gs = groups_for(list(p.words), m)
        ncand.append(len(gs))
        for l, t in enumerate(p.groups):
            k = frozenset(t)
            if k in gs:
                hit[l] += 1
                x = rows.get((pid, "YGBP"[l]))
                if x and x["bucket"] == "never" and not x["emb"] and not x["compound"]:
                    new[l] += 1
                if l == 3:
                    ex.append((p.titles[3], gs[k][0], gs[k][1]))
    n = len(pm)
    res = {"boards": n, "recall_by_level": [h / n for h in hit], "new_vs_all_other_sources": new,
           "cands_per_board_mean": sum(ncand) / n, "cands_per_board_median": sorted(ncand)[n // 2],
           "purple_examples": ex}
    (HERE / f"expand_{split}_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "purple_examples"}))
    for t in ex[:20]:
        print("  ", t)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
