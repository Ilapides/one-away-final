"""Does re-asking on the remaining words find real groups the full-board suggestions missed? (dev, no scorer)"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json
from collections import defaultdict
import numpy as np
import residual_play as R
from src.pipeline import CAND_DIR, cand_key

rd = R.residual_samples("dev")
st = defaultdict(lambda: np.zeros((4, 4)))  # rows: true groups, full-board LLM found, re-suggest found, re-suggest only
for pid in R.S["dev"]:
    p = R.P[pid]
    raw = json.loads((CAND_DIR / cand_key(R.CFG) / f"{pid}.json").read_text())
    full = {R.sid(tuple(g)) for s in raw["samples"] for g, _ in s}
    for m in R.boards(p):
        res = {R.sid(g) for s in rd[(pid, m)] for g, _ in s}
        n = bin(m).count("1")
        for l, t in enumerate(p.groups):
            i = R.sid(t)
            if R.MASKS[i] & ~m == 0:
                a = st[n]; a[0, l] += 1; a[1, l] += i in full; a[2, l] += i in res; a[3, l] += (i in res and i not in full)
out = {}
for n, a in sorted(st.items()):
    out[n] = {"true_groups": a[0].astype(int).tolist(), "full_board_by_colour": (a[1] / a[0]).round(3).tolist(),
              "resuggest_by_colour": (a[2] / a[0]).round(3).tolist(), "resuggest_only_by_colour": (a[3] / a[0]).round(3).tolist(),
              "full_board_all": round(a[1].sum() / a[0].sum(), 3), "resuggest_all": round(a[2].sum() / a[0].sum(), 3),
              "union_all": round((a[1].sum() + a[3].sum()) / a[0].sum(), 3)}
    print(n, "words:", out[n])
(R.HERE / "residual_recall_dev.json").write_text(json.dumps(out, indent=1))
