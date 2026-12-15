"""Single entry point for the Connections pilot. Resumable: every LLM call is cached.

Usage:
    python run_pilot.py suggest [--splits train,dev,test]   # LLM + embedding candidates (cached)
    python run_pilot.py ablate                              # pre-round-1 suggester ablation (train[:30])
    python run_pilot.py precompute                          # partitions + intersection table
    python run_pilot.py p0 --splits test,pre_cutoff         # LLM-only baseline (cached)
    python run_pilot.py round --round 1 --phase dev         # fit scorer on train, diagnostics + games on dev
    python run_pilot.py round --round 1 --phase test        # locked test evaluation
    python run_pilot.py all --round 1
Environment: OLLAMA_HOST=host:port if Ollama is not on localhost.
"""
from __future__ import annotations

import argparse
import sys
import time

from src import pipeline


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["suggest", "ablate", "precompute", "round", "p0", "all"])
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--phase", default="dev", choices=["dev", "test", "extra"])
    ap.add_argument("--p0-model", default=None)
    args = ap.parse_args(argv)
    splits = args.splits.split(",")
    t0 = time.time()
    if args.stage == "ablate":
        from src import ablation
        ablation.run(workers=args.workers)
    if args.stage in ("suggest", "all"):
        pipeline.run_suggest(splits, round_=args.round, workers=args.workers)
    if args.stage in ("precompute", "all"):
        pipeline.run_precompute()
    if args.stage in ("p0", "all"):
        pipeline.run_p0(splits, workers=args.workers, model=args.p0_model)
    if args.stage in ("round", "all"):
        pipeline.run_round(args.round, phase=args.phase, workers=args.workers)
        if args.phase == "extra":
            pipeline.pooled_summary(args.round, ("test", "extra"))
    print(f"[run_pilot] {args.stage} done in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
