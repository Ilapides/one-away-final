"""How often the 8B model, asked to repair a one-away guess, names the exact fix (CPU, cached answers only).

Reads every cached answer from p2l.py (prompt repair_v1: 3 samples per one-away, training and development
puzzles) and checks it against the real groups: the odd word out and its replacement must both be right.
Writes exact_fix_rate.json next to this file.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json
import re
from collections import defaultdict
from pathlib import Path

HERE = _P.results_dir(__file__)
PUZ = {}
for line in ((_P.REPO / "data/connections-data/data/all_puzzles.jsonl")).read_text().splitlines():
    d = json.loads(line)
    PUZ[d["date"]] = [{x["content"].upper() for x in c["cards"]} for c in d["categories"]]
SPLIT = {p: k for k, v in json.loads(((_P.REPO / "splits/splits.json")).read_text()).items()
         if isinstance(v, list) for p in v}

tally = defaultdict(lambda: {"answers": 0, "valid": 0, "right_odd_word": 0, "exact_fix": 0})
for f in sorted((HERE / "cache/llm/repair_v1").glob("*.json")):
    d = json.loads(f.read_text())
    pid = f.name[:10]
    msg = d["payload"]["messages"][0]["content"]
    guess = [w.strip() for w in re.search(r"We guessed these four words: (.*)\.\n", msg).group(1).split(",")]
    others = [w.strip() for w in re.search(r"remaining words: (.*)\.\n", msg).group(1).split(",")]
    group = next(g for g in PUZ[pid] if len(g & set(guess)) == 3)
    odd, fix = (set(guess) - group).pop(), (group - set(guess)).pop()
    t = tally[SPLIT[pid]]
    t["answers"] += 1
    try:
        a = json.loads(d["content"])
        o, r = str(a["odd_one_out"]).strip().upper(), str(a["replacement"]).strip().upper()
    except (json.JSONDecodeError, KeyError, TypeError):
        continue
    t["valid"] += o in guess and r in others
    t["right_odd_word"] += o == odd
    t["exact_fix"] += o == odd and r == fix

out = dict(tally)
out["all"] = {k: sum(v[k] for v in tally.values()) for k in ("answers", "valid", "right_odd_word", "exact_fix")}
for v in out.values():
    v["exact_fix_rate"] = round(v["exact_fix"] / v["answers"], 4)
(HERE / "exact_fix_rate.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
