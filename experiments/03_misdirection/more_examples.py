"""Three more concrete examples for the report (all from saved outputs, no model calls).

1. Control boards: purple groups the 8B suggested on a control board (no deliberate decoys) but never on
   their real board (pilot candidate cache, same 6 attempts).
2. Wordplay found only by code: real dev groups in the code wordplay candidates that no 8B attempt
   (18 per puzzle) suggested.
3. Feedback repair: dev puzzles where greedy and best-guess got the same "one away" and only best-guess
   then solved that group.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from pathlib import Path

HOME = _P.REPO
sys.path.insert(0, str(_P.REPO))
from src.data import load_all  # noqa: E402
from src.config import ROUNDS  # noqa: E402
CFG = ROUNDS[1]
from src.pipeline import cand_key  # noqa: E402

P = load_all()
CAND = (_P.REPO / "cache/candidates") / cand_key(CFG)
words = lambda p, g: [p.words[i] for i in sorted(g)]


def suggested(samples):
    return {frozenset(g) for s in samples for g, _ in s}


# 1. control boards
ctrl = []
boards = json.loads(((_P.RESULTS / "04_control_boards/boards.json")).read_text())
for b in boards:
    c = json.loads(((_P.RESULTS / f"04_control_boards/cand/{b['pid']}.json")).read_text())
    mix_s = suggested(c["samples"])
    for gi, (g, title, src) in enumerate(zip(b["groups"], b["titles"], b["sources"])):
        rp = P[src]
        real_g = next(rg for rg in rp.group_sets if {rp.words[i] for i in rg} == {b["words"][i] for i in g})
        lvl = rp.group_sets.index(real_g)
        f = CAND / f"{src}.json"
        if lvl != 3 or not f.exists():
            continue
        real_s = suggested(json.loads(f.read_text())["samples"])
        if frozenset(g) in mix_s and real_g not in real_s:
            ctrl.append({"title": title, "words": [b["words"][i] for i in g], "real_date": src,
                         "real_board": {t: words(rp, rg) for t, rg in zip(rp.titles, rp.group_sets)},
                         "control_board": {t: [b["words"][i] for i in gg] for t, gg in zip(b["titles"], b["groups"])}})

# 2. wordplay only by code
wp = json.loads(((_P.RESULTS / "05_dimensions/wordplay_code/wordplay_dev.json")).read_text())["cands"]
samp = _P.SAMPLES
llm = {}
for fn in ("llama3.1-8b_dev_s0-8.jsonl", "llama3.1-8b_dev_s9-17.jsonl"):
    for line in (samp / fn).read_text().splitlines():
        r = json.loads(line)
        llm.setdefault(r["pid"], set()).update(frozenset(g) for g, _ in r.get("groups", []))
code_only = []
for pid, cands in wp.items():
    p = P[pid]
    for g, how in cands:
        if frozenset(g) in p.group_sets and frozenset(g) not in llm.get(pid, set()):
            code_only.append({"pid": pid, "title": p.titles[p.group_sets.index(frozenset(g))],
                              "words": words(p, g), "how": how})

# 3. feedback repair
rep = []
R = (_P.REPO / "results/round1/dev")
for f in sorted((R / "P2_map").glob("*.json")):
    b = json.loads(f.read_text()); gr = json.loads((R / "P1_greedy" / f.name).read_text())
    p = P[b["pid"]]
    for i, h in enumerate(b["history"]):
        if h["feedback"] != "one_away":
            continue
        nxt = next((x for x in b["history"][i + 1:] if x["feedback"] == "correct"
                    and len(set(x["guess"]) & set(h["guess"])) == 3), None)
        g_same = any(set(x["guess"]) == set(h["guess"]) for x in gr["history"])
        if nxt and g_same and not gr["won"] and b["won"]:
            rep.append({"pid": b["pid"], "one_away": h["guess"], "fix": nxt["guess"],
                        "best_guess_history": b["history"], "greedy_history": gr["history"],
                        "board": {t: words(p, g) for t, g in zip(p.titles, p.group_sets)}})
            break

out = {"control": ctrl, "code_only": code_only, "repair": rep}
_P.results_dir(__file__).joinpath("more_examples.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"== {k}: {len(v)}")
    for e in v[:8]:
        print(" ", {x: e[x] for x in e if x not in ("real_board", "control_board", "best_guess_history", "greedy_history", "board")})
