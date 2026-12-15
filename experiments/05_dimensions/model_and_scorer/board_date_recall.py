"""Recall of real groups on 2023 puzzles (the 60 pre-cutoff puzzles) against the development puzzles, per model,
3 samples per prompt. Same parsing and recall definition as recall_curve.py. Llama 3 8B's training data ends
before Connections launched (June 2023), so a gap for that model cannot be memorisation.
Reads results/model_outputs/samples/*.jsonl; writes board_date_recall.json next to this file."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from pathlib import Path
sys.path.insert(0, str(_P.REPO))
from src.data import load_all
P = load_all()
SAMPLES = _P.SAMPLES
FILES = {"llama3-8b": ("llama3-8b_pre_cutoff_s0-2", "llama3-8b_dev_s0-2"),
         "llama3.1-8b": ("llama3.1-8b_precut_s0-2", "llama3.1-8b_dev_s0-8"),
         "qwen2.5-14b": ("qwen2.5-14b_precut_s0-2", "qwen2.5-14b_dev_s0-2")}


def recall(stem, years=None):
    recs = [json.loads(l) for l in (SAMPLES / f"{stem}.jsonl").read_text().splitlines()]
    pids = sorted({r["pid"] for r in recs if years is None or r["pid"][:4] in years})
    hit = 0
    for pid in pids:
        prop = {frozenset(g) for r in recs if r["pid"] == pid and r["seed"] < 3 and "groups" in r for g, _ in r["groups"]}
        hit += sum(frozenset(t) in prop for t in P[pid].groups)
    return {"puzzles": len(pids), "recall": round(hit / (4 * len(pids)), 4)}


out = {}
for model, (pre, dev) in FILES.items():
    out[model] = {"2023": recall(pre), "dev_all": recall(dev), "dev_2024": recall(dev, {"2024"})}
    print(model, out[model])
_P.results_dir(__file__).joinpath("board_date_recall.json").write_text(json.dumps(out, indent=1))
