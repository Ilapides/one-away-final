"""Held-out test of candidate C (plan: PLAN_C_heldout.md, frozen before the run; its SHA-256 is in heldout_C.log).
  heldout_C.py gpu     Qwen3 14B reasoning check on each held-out puzzle's top contested pair (2 checks per puzzle)
  heldout_C.py play    refit, play baseline and C with both players, paired bootstrap; writes data/C_heldout.json
Baseline features match analysis/mix_eval.py ("two models + wordplay"); train-fit features and the C features
match the development screen (gpu_runs.py C, step3.py C)."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(_P.EXP / "06_candidate_improvements"))  # candidate-screen modules
from common import MASKS, PLAYERS, S, SAMP, M, GroupScorer, base_feats, load_samples, paired_diff, play_all, sid
import stack
from analyze import fitting_words

LEVERS = _P.RESULTS / "06_candidate_improvements"
OUTDIR = _P.results_dir(__file__)
MIX = _P.RESULTS / "01_model_vs_system" / "mix_eval.json"
EP = S["test"] + S["extra"]
OUT = OUTDIR / "C_heldout.jsonl"
RES = OUTDIR / "C_heldout.json"
GAMES = OUTDIR / "C_heldout_games.json"
CAP = 2


def heldout_feats():
    Le = {}
    for sp in ("test", "extra"):
        for r in ("s0-8", "s9-17"):
            Le.update(load_samples(SAMP / f"llama3.1-8b_{sp}_{r}.jsonl"))
    Qe = M.samples("qwen2.5-14b", "devtwo")
    wpe = {**stack.wp_cands("test"), **stack.wp_cands("extra")}
    return M.feats(EP, Le, Qe, 9, 9, wpe)


def gpu():
    import gpu_runs as G  # needs OLLAMA_HOST; the play step does not
    fe = heldout_feats()
    jobs = [(f, s) for f in fe for s in G.contested(f, CAP)]
    print(f"{len(fe)} puzzles, {len(jobs)} checks", flush=True)
    t0, done = time.time(), [0]

    def work(j):
        f, s = j
        try:
            rec = G.VT.ask(G.V.PROMPT.format(board=", ".join(f.puzzle.words), group=", ".join(G.words_of(f, s))),
                           f"{f.puzzle.pid}_{s}")
            d = json.loads(rec["content"])
            r = {"pid": f.puzzle.pid, "sid": s, "connection": str(d.get("connection", "")),
                 "fits": [str(x) for x in d.get("fits", [])], "confidence": d.get("confidence"), "secs": rec["secs"]}
        except Exception as e:  # noqa: BLE001
            r = {"pid": f.puzzle.pid, "sid": s, "error": repr(e)[:200]}
        done[0] += 1
        if done[0] % 20 == 0:
            print(f"[C heldout] {done[0]}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        return r
    with ThreadPoolExecutor(4) as ex:
        recs = list(ex.map(work, jobs))
    OUT.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"[C heldout] {len(recs)} records, {sum('error' in r for r in recs)} errors, {time.time() - t0:.0f}s", flush=True)


def jl(p):
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def add_c(feats, ans):
    out = []
    for f in feats:
        board, rows = list(f.puzzle.words), []
        for s in f.ids:
            r = ans.get((f.puzzle.pid, int(s)))
            if r is None:
                rows.append([0, 0, 0]); continue
            own = {b for b in range(16) if MASKS[s] >> b & 1}
            nolink = float(r["connection"].strip().lower() in ("none", "no", "", "n/a"))
            rows.append([1, nolink, min(len(fitting_words(r["fits"], board) - own), 6)])
        out.append(replace(f, X=np.hstack([f.X, np.array(rows, float).reshape(len(f.ids), 3)])))
    return out


def play():
    ftr, _ = base_feats()
    fe = heldout_feats()
    recs = jl(OUT)
    ans = {(r["pid"], r["sid"]): r for r in jl(LEVERS / "out" / "C_trainfit.jsonl") + recs if "connection" in r}
    games = {}
    for name, tr, ev in (("baseline", ftr, fe), ("C", add_c(ftr, ans), add_c(fe, ans))):
        sc = GroupScorer().fit(tr)
        games[name] = play_all([(pl, f.puzzle, sc.group_probs(f), f.emb_mean, None, {}) for f in ev for pl in PLAYERS])
    truth = {f.puzzle.pid: {sid(t) for t in f.puzzle.groups} for f in fe}
    res = {"plan": "PLAN_C_heldout.md", "n_puzzles": len(EP),
           "checks": {"jobs": len(recs), "answered": sum("connection" in r for r in recs),
                      "errors": sum("error" in r for r in recs),
                      "checked_groups_that_are_real": sum(1 for r in recs if "connection" in r and r["sid"] in truth[r["pid"]]),
                      "gpu_seconds_sum_of_call_latencies": float(sum(r.get("secs", 0) for r in recs))}}
    for pl in PLAYERS:
        res[pl] = {n: {"win": float(np.mean([games[n][pl][p]["won"] for p in EP])),
                       "groups_solved": float(np.mean([games[n][pl][p]["groups_solved"] for p in EP]))} for n in games}
        d = paired_diff(games["C"][pl], games["baseline"][pl], EP)
        res[pl]["diff_C_minus_baseline"] = {"diff": d[0], "lo": d[1], "hi": d[2]}
    mix = json.loads(MIX.read_text())["two models + wordplay"]["win"]
    res["baseline_sanity"] = {"mix_eval_best_guess": mix["P2_map"], "mix_eval_look_ahead": mix["P3_lookahead"],
                              "here_best_guess": res["best-guess"]["baseline"]["win"],
                              "here_look_ahead": res["look-ahead"]["baseline"]["win"]}
    lo = res["best-guess"]["diff_C_minus_baseline"]["lo"]
    res["decision"] = "confirmed gain" if lo > 0 else "no confirmed gain"
    RES.write_text(json.dumps(res, indent=1, default=float))
    GAMES.write_text(json.dumps({n: {pl: {p: {"won": g[pl][p]["won"], "groups_solved": g[pl][p]["groups_solved"]}
                                          for p in EP} for pl in PLAYERS} for n, g in games.items()}, default=float))
    print(json.dumps(res, indent=1, default=float), flush=True)


if __name__ == "__main__":
    {"gpu": gpu, "play": play}[sys.argv[1]]()
