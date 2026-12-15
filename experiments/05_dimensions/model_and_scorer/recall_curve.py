"""Recall of true groups by colour vs. number of suggester samples, per model (dev, LLM-only;
groups parsed by the pilot's parser). Reads results/model_outputs/samples/*.jsonl."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from pathlib import Path
sys.path.insert(0, str(_P.REPO))
from src.data import load_all
P = load_all()
out = {}
for f in sorted((_P.SAMPLES).glob("*_dev_*.jsonl")):
    recs = [json.loads(l) for l in f.read_text().splitlines()]
    seeds = sorted({r["seed"] for r in recs}); pids = sorted({r["pid"] for r in recs})
    curve = {}
    for k in range(1, len(seeds) + 1):
        hit = [0] * 4
        for pid in pids:
            prop = {frozenset(g) for r in recs if r["pid"] == pid and r["seed"] < k and "groups" in r for g, _ in r["groups"]}
            for l, t in enumerate(P[pid].groups):
                hit[l] += frozenset(t) in prop
        curve[k] = [h / len(pids) for h in hit]
    out[f.stem] = {"errors": sum("error" in r for r in recs), "curve": curve}
    print(f.stem, "errors", out[f.stem]["errors"])
    for k, v in curve.items():
        print(f"  {k} sample(s) per prompt: Y {v[0]:.2f} G {v[1]:.2f} B {v[2]:.2f} P {v[3]:.2f}  all {sum(v)/4:.3f}")
_P.results_dir(__file__).joinpath("recall_curve.json").write_text(json.dumps(out, indent=1))
