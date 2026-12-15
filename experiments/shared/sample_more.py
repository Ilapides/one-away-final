"""Draw extra suggester samples (any model, any seeds) on one split, through the pilot's own
cached `llm_suggest_sample`, and dump the parsed groups for offline recall analysis.

  python sample_more.py --model llama3.1:8b --split dev --seeds 0-8 --out samples/llama8b_dev.jsonl

Cache hits cost nothing, so seeds 0-2 for llama3.1:8b replay the pilot's own samples.
Writes only under this checkout (cache/ and --out). Never touches the unused or final-test puzzles:
--split must be one of train, dev, test, extra, pre_cutoff.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import candidates as C  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402

ALLOWED = {"train", "dev", "test", "extra", "pre_cutoff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True, choices=sorted(ALLOWED))
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--prompts", default="suggest_v3b,suggest_v3c")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train-fit", action="store_true", help="use the 120 scorer-fit train puzzles")
    ap.add_argument("--temp", type=float, default=None, help="override suggester temperature")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.temp is not None:
        C.TEMPERATURE = a.temp
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = range(lo, hi + 1)
    puzzles, splits = load_all(), get_splits()
    if a.train_fit:
        from src.config import ROUNDS
        from src.pipeline import train_fit_pids
        pids = train_fit_pids(ROUNDS[1]["train_fit_n"])
    else:
        pids = splits[a.split][: a.limit or None]
    jobs = [(pid, pv, s) for pid in pids for pv in a.prompts.split(",") for s in seeds]
    t0, done = time.time(), [0]

    def work(job):
        pid, pv, s = job
        try:
            groups = C.llm_suggest_sample(puzzles[pid], s, model=a.model, prompt_version=pv)
            rec = {"pid": pid, "prompt": pv, "seed": s, "groups": [[list(g), cat] for g, cat in groups]}
        except Exception as e:  # keep going; record the failure
            rec = {"pid": pid, "prompt": pv, "seed": s, "error": repr(e)[:300]}
        done[0] += 1
        if done[0] % 50 == 0:
            print(f"[{a.model}] {done[0]}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        return rec

    with ThreadPoolExecutor(a.workers) as ex:
        recs = list(ex.map(work, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    errs = sum("error" in r for r in recs)
    print(f"[{a.model}] {len(recs)} samples, {errs} errors, {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
