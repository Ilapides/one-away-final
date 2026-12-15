"""Which dev true groups does extra sampling help? (dev only, existing samples; no GPU)

Buckets for every dev true group (100 boards x 4):
  found-early  proposed by the LLM within 3+3 samples (seeds 0-2 of each prompt, the pilot setting)
  found-late   first proposed at samples 4-9 of a prompt (only with 9+9)
  never        not proposed in any of the 18 samples
Breakdowns: colour; purple type (title rules); votes out of 18; prompt style; whether the pilot's
embedding top-100 or the compound wordplay generator (v1, closed compounds) already finds it.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HOME = _P.REPO
sys.path.insert(0, str(_P.REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from purple_types import classify  # noqa: E402
from src.config import ROUNDS  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402
from src.pipeline import load_features  # noqa: E402
from src.subsets import sid  # noqa: E402

P, S = load_all(), get_splits()
pids = S["dev"]
recs = [json.loads(l) for l in ((_P.SAMPLES / "llama3.1-8b_dev_s0-8.jsonl")).read_text().splitlines()]
comp = json.loads(((_P.RESULTS / "05_dimensions/wordplay_code/compound_dev.json")).read_text())
emb = {f.puzzle.pid: set(f.cands.emb_rank) for f in load_features(ROUNDS[1], pids, P)}

props = defaultdict(list)   # (pid, frozenset group) -> list of (prompt, seed)
for r in recs:
    for g, _ in r.get("groups", []):
        props[(r["pid"], frozenset(g))].append((r["prompt"], r["seed"]))

rows = []
LV = "YGBP"
for pid in pids:
    p = P[pid]
    for l, t in enumerate(p.groups):
        key = (pid, frozenset(t))
        hits = {(pr, s) for pr, s in props.get(key, [])}   # dedupe repeats within a sample
        if not hits:
            b = "never"
        elif any(s <= 2 for _, s in hits):
            b = "early"
        else:
            b = "late"
        prompts = {pr for pr, _ in hits}
        rows.append({
            "pid": pid, "level": LV[l], "bucket": b, "votes": len(hits),
            "votes_early": sum(s <= 2 for _, s in hits),
            "prompt": "both" if len(prompts) == 2 else ("v3b only" if prompts == {"suggest_v3b"} else ("v3c only" if prompts else "none")),
            "emb": sid(tuple(sorted(t))) in emb[pid],
            "compound": list(sorted(t)) in comp[pid],
            "ptype": classify(p.titles[l]) if l == 3 else None,
        })


def tab(key, filt=lambda r: True):
    c = defaultdict(Counter)
    for r in rows:
        if filt(r):
            c[r[key]][r["bucket"]] += 1
    return {k: {"n": sum(v.values()), "early": v["early"], "late": v["late"], "never": v["never"]} for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))}


def vbin(v):
    return "0" if v == 0 else "1" if v == 1 else "2-3" if v <= 3 else "4-8" if v <= 8 else "9-18"


for r in rows:
    r["votes_bin"] = vbin(r["votes"])
out = {
    "n_groups": len(rows),
    "overall": tab("bucket"),
    "by_colour": tab("level"),
    "by_purple_type": tab("ptype", lambda r: r["level"] == "P"),
    "by_votes_18": tab("votes_bin"),
    "by_prompt": tab("prompt"),
    "by_embedding": tab("emb"),
    "by_compound": tab("compound"),
    "late_found_also_by": {"embedding": sum(r["emb"] for r in rows if r["bucket"] == "late"),
                           "compound": sum(r["compound"] for r in rows if r["bucket"] == "late"),
                           "n_late": sum(r["bucket"] == "late" for r in rows)},
    "never_found_but_by": {"embedding": sum(r["emb"] for r in rows if r["bucket"] == "never"),
                           "compound": sum(r["compound"] for r in rows if r["bucket"] == "never"),
                           "n_never": sum(r["bucket"] == "never" for r in rows)},
    "rows": rows,
}
_P.results_dir(__file__).joinpath("sampling_buckets.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    if k != "rows":
        print(k, json.dumps(v))
