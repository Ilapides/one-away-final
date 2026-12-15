"""Model runs (GPU) for candidates C, D and E, dev and train-fit only (train-fit is needed to fit the scorer the usual way).
All model outputs are computed once per puzzle on the initial board and cached; players run later on CPU.

  gpu_runs.py C SPLIT CAP [LIMIT]   qwen3:14b reasoning check on contested pairs (top 10, share exactly 3 words),
                                    highest combined score first, at most CAP group checks per puzzle
  gpu_runs.py D SPLIT [LIMIT]       llama3.1:8b confirms the top 5 letter-transformed groups per puzzle
  gpu_runs.py E SPLIT [LIMIT]       llama3.1:8b: "assume this group, split the other 12" for each top-10 candidate
  gpu_runs.py EMBED                 embed the transformed words D0 lacked (nomic-embed-text), then rerun D0
Writes out/{C,D,E}_{split}.jsonl (append-safe: model calls are cached on disk, reruns are free).
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import itertools, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from common import MASKS, P, SAMP, TP, DP, GroupScorer, base_feats, load_samples, sid  # noqa: F401
import verify_think as VT
import verify as V
from src import llm

HERE = _P.results_dir(__file__)
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
FTR, FDV = base_feats()
SC = GroupScorer().fit(FTR)
FEATS = {"trainfit": FTR, "dev": FDV}


def words_of(f, s):
    return [f.puzzle.words[b] for b in range(16) if MASKS[s] >> b & 1]


def contested(f, cap):
    pr = SC.predict(f)
    order = np.argsort(-pr)[:10]
    pairs = [(pr[a] + pr[b], f.ids[a], f.ids[b]) for a, b in itertools.combinations(order, 2)
             if np.bitwise_count(MASKS[f.ids[a]] & MASKS[f.ids[b]]) == 3]
    out = []
    for _, a, b in sorted(pairs, key=lambda t: -t[0]):
        for s in (int(a), int(b)):
            if s not in out and len(out) < cap:
                out.append(s)
    return out


def run(kind, split, jobs, fn, workers):
    t0, done = time.time(), [0]

    def work(j):
        try:
            r = fn(j)
        except Exception as e:  # noqa: BLE001
            r = {"pid": j[0].puzzle.pid, "error": repr(e)[:200]}
        done[0] += 1
        if done[0] % 20 == 0:
            print(f"[{kind} {split}] {done[0]}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        return r
    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(work, jobs))
    (OUT / f"{kind}_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"[{kind} {split}] {len(recs)} records, {sum('error' in r for r in recs)} errors, {time.time() - t0:.0f}s", flush=True)


def C(split, cap, limit):
    fs = FEATS[split][:limit]
    jobs = [(f, s) for f in fs for s in contested(f, cap)]

    import os
    deadline = float(os.environ.get("C_DEADLINE", "inf"))

    def fn(j):
        f, s = j
        if time.time() > deadline and not VT_cached(f, s):
            return {"pid": f.puzzle.pid, "sid": s, "skipped": "deadline"}
        rec = VT.ask(V.PROMPT.format(board=", ".join(f.puzzle.words), group=", ".join(words_of(f, s))), f"{f.puzzle.pid}_{s}")
        d = json.loads(rec["content"])
        return {"pid": f.puzzle.pid, "sid": s, "connection": str(d.get("connection", "")), "fits": [str(x) for x in d.get("fits", [])],
                "confidence": d.get("confidence"), "secs": rec["secs"]}
    run("C", split, jobs, fn, 4)


def VT_cached(f, s):
    import hashlib
    prompt = V.PROMPT.format(board=", ".join(f.puzzle.words), group=", ".join(words_of(f, s)))
    payload = {"model": VT.MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": True,
               "format": V.SCHEMA, "options": {"temperature": 0.6, "seed": 0, "num_predict": 6000, "num_ctx": 8192}}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return (VT.CACHE / f"{f.puzzle.pid}_{s}__{key}.json").exists()


SPLIT_PROMPT = (
    "These are the 16 words of a word-grouping puzzle with four hidden groups of four:\n{board}\n\n"
    "Assume this is one of the groups: {group}.\n"
    "Split the other 12 words ({rest}) into three groups of four, each sharing a specific connection, and name each "
    "connection. Use every one of the 12 words exactly once.\n"
    'Respond in JSON: {{"groups": [{{"name": "...", "words": ["...", "...", "...", "..."]}}, ...]}}'
)
SPLIT_SCHEMA = {"type": "object", "properties": {"groups": {"type": "array", "items": {"type": "object", "properties": {
    "name": {"type": "string"}, "words": {"type": "array", "items": {"type": "string"}}}, "required": ["name", "words"]}}},
    "required": ["groups"]}


def E(split, limit):
    fs = FEATS[split][:limit]
    jobs = [(f, int(f.ids[j])) for f in fs for j in np.argsort(-SC.predict(f))[:10]]

    def fn(j):
        f, s = j
        g = words_of(f, s)
        rest = [w for w in f.puzzle.words if w not in g]
        t0 = time.time()
        text = llm.chat([{"role": "user", "content": SPLIT_PROMPT.format(board=", ".join(f.puzzle.words), group=", ".join(g),
                                                                        rest=", ".join(rest))}],
                        model="llama3.1:8b", tag=f"{f.puzzle.pid}_{s}", prompt_version="assume_split_v1", temperature=0.0,
                        fmt=SPLIT_SCHEMA, num_predict=400)
        d = json.loads(text)
        return {"pid": f.puzzle.pid, "sid": s, "groups": [[str(x).upper() for x in gg.get("words", [])] for gg in d.get("groups", [])],
                "names": [str(gg.get("name", "")) for gg in d.get("groups", [])], "secs": time.time() - t0}
    run("E", split, jobs, fn, 8)


CONFIRM_PROMPT = (
    "Four words from a word puzzle were transformed ({op}): {pairs}.\n"
    "Do the four RESULTING words share one specific connection (a category they all belong to)? If yes, name it; if not, "
    'say "none".\nRespond in JSON: {{"connection": "..."}}'
)
OPS = {"drop_first": "first letter removed", "drop_last": "last letter removed", "reverse": "spelled backwards",
       "hidden": "a word hidden inside each", "homophone": "a word that sounds the same"}


def D(split, limit):
    d0 = json.loads((HERE / "data" / f"D0_top5_{split}.json").read_text())
    jobs = [(FEATS[split][0], g) for g in d0 if any(f.puzzle.pid == g["pid"] for f in FEATS[split][:limit])]

    def fn(j):
        _, g = j
        pairs = ", ".join(f"{a} -> {b}" for a, b in zip(g["words"], g["transformed"]))
        t0 = time.time()
        text = llm.chat([{"role": "user", "content": CONFIRM_PROMPT.format(op=OPS[g["op"]], pairs=pairs)}], model="llama3.1:8b",
                        tag=f"{g['pid']}_{g['sid']}_{g['op']}", prompt_version="letterop_confirm_v1", temperature=0.0,
                        fmt={"type": "object", "properties": {"connection": {"type": "string"}}, "required": ["connection"]},
                        num_predict=100)
        c = str(json.loads(text).get("connection", ""))
        return {**g, "connection": c, "confirmed": c.strip().lower() not in ("none", "no", "", "n/a"), "secs": time.time() - t0}
    run("D", split, jobs, fn, 8)


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "C":
        C(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif k == "E":
        E(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif k == "D":
        D(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
