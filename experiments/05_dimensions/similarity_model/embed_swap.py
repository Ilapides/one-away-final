"""GPU, minutes: word similarities with a different embedding model, for train-fit, dev, test, extra.
Writes sim/{model}/{pid}.json (16x16 cosine). analyze_swap.py compares recall and wins (CPU)."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from pathlib import Path
import numpy as np
HERE = _P.results_dir(__file__)
sys.path.insert(0, str(_P.REPO))
from src import llm
from src.config import ROUNDS
from src.data import get_splits, load_all
from src.pipeline import train_fit_pids
llm.EMB_CACHE_DIR = HERE / "cache"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3-embedding:0.6b"
PREFIX = sys.argv[2] if len(sys.argv) > 2 else ""
P, S = load_all(), get_splits()
out = HERE / "sim" / MODEL.replace(":", "_"); out.mkdir(parents=True, exist_ok=True)
pids = train_fit_pids(ROUNDS[1]["train_fit_n"]) + S["dev"] + S["test"] + S["extra"]
for n, pid in enumerate(pids):
    v = np.array(llm.embed([w.lower() for w in P[pid].words], model=MODEL, prefix=PREFIX))
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    (out / f"{pid}.json").write_text(json.dumps(np.round(v @ v.T, 5).tolist()))
print(MODEL, len(pids), "boards")
