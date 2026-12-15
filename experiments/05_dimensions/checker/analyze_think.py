"""Reasoning verifier (qwen3:14b, thinking) vs plain qwen2.5:14b on the same dev candidates.
Discrimination between real groups and wrong candidates, and how often the top candidate by each
verifier's verdict is a real group. Reads the think cache directly, so it works mid-run."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from pathlib import Path
import numpy as np
HERE = _P.results_dir(__file__)
sys.path.insert(0, str(HERE))
from analyze import fitting_words, load_verdicts  # noqa: E402
from src.data import load_all  # noqa: E402
from src.subsets import MASKS, sid  # noqa: E402

P = load_all()
plain = load_verdicts("qwen2.5-14b", "dev")
think = {}
for f in (HERE / "cache" / "think").glob("*.json"):
    pid, rest = f.stem.split("_", 1)
    s = int(rest.split("__")[0])
    try:
        d = json.loads(json.loads(f.read_text())["content"])
        think[(pid, s)] = {"fits": [str(x) for x in d.get("fits", [])], "confidence": d.get("confidence"),
                           "connection": str(d.get("connection", ""))}
    except Exception:
        pass


def feats(r, pid, s):
    board = list(P[pid].words)
    own = {b for b in range(16) if MASKS[s] >> b & 1}
    fit = fitting_words(r["fits"], board)
    c = r.get("confidence")
    return {"all4": len(fit & own) == 4, "extra": len(fit - own), "conf": c if isinstance(c, (int, float)) else 0,
            "none": r["connection"].strip().lower() in ("none", "no", "")}


rows = []
for (pid, s), r in think.items():
    if (pid, s) not in plain:
        continue
    true = s in {sid(g) for g in P[pid].groups}
    rows.append((pid, true, feats(r, pid, s), feats(plain[(pid, s)], pid, s)))
out = {"n_candidates": len(rows), "n_true": sum(t for _, t, _, _ in rows), "puzzles": len({p for p, *_ in rows})}
for name, j in (("reasoning", 2), ("plain14b", 3)):
    for lab, sel in (("true", True), ("wrong", False)):
        x = [r[j] for r in rows if r[1] == sel]
        out[f"{name} {lab}"] = {"all4": float(np.mean([a["all4"] for a in x])), "extra_mean": float(np.mean([a["extra"] for a in x])),
                                "conf_mean": float(np.mean([a["conf"] for a in x])), "none": float(np.mean([a["none"] for a in x]))}
    # top pick per puzzle: score = conf + 2*all4 - extra
    hits = []
    for pid in {p for p, *_ in rows}:
        cand = [(r[j]["conf"] + 2 * r[j]["all4"] - 0.5 * r[j]["extra"] - 3 * r[j]["none"], r[1]) for r in rows if r[0] == pid]
        hits.append(max(cand)[1])
    out[f"{name} top pick is real"] = float(np.mean(hits))
print(json.dumps(out, indent=1))
(HERE / "think_vs_plain.json").write_text(json.dumps(out, indent=1))
