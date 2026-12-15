"""Reasoning verifier (GPU): does a model that thinks before answering separate real groups from decoys?

Same question as verify.py, asked to qwen3:14b with thinking on. Dev only, the 10 best-scoring
candidates per puzzle at the pilot setting (1000 calls). Measures discrimination (real vs wrong
answers) and how often ranking candidates by its verdict puts a real group first; no scorer refit,
because train-fit is not run (time). Own cache in cache/think/.
  python verify_think.py [K] [LIMIT]
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import hashlib, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = _P.results_dir(__file__)
sys.path.insert(0, str(HERE))
import verify  # noqa: E402

MODEL = "qwen3:14b"
HOST = os.environ["OLLAMA_HOST"].rstrip("/")
if not HOST.startswith("http"):
    HOST = "http://" + HOST
CACHE = HERE / "cache" / "think"; CACHE.mkdir(parents=True, exist_ok=True)


def ask(prompt, tag):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": True,
               "format": verify.SCHEMA, "options": {"temperature": 0.6, "seed": 0, "num_predict": 6000, "num_ctx": 8192}}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    p = CACHE / f"{tag}__{key}.json"
    if p.exists():
        return json.loads(p.read_text())
    req = urllib.request.Request(HOST + "/api/chat", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        m = json.loads(r.read())["message"]
    rec = {"content": m.get("content", ""), "thinking_chars": len(m.get("thinking", "") or ""),
           "thinking": (m.get("thinking") or "")[:3000], "secs": time.time() - t0}
    p.write_text(json.dumps(rec))
    return rec


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    jobs = verify.top_candidates("dev", k)
    if limit:
        jobs = jobs[: limit * k]
    t0, done = time.time(), [0]

    def work(job):
        pid, board, sid, words = job
        try:
            rec = ask(verify.PROMPT.format(board=", ".join(board), group=", ".join(words)), f"{pid}_{sid}")
            d = json.loads(rec["content"])
            r = {"pid": pid, "sid": sid, "connection": str(d.get("connection", "")), "fits": [str(x) for x in d.get("fits", [])],
                 "confidence": d.get("confidence"), "thinking_chars": rec["thinking_chars"], "secs": rec["secs"]}
        except Exception as e:  # noqa: BLE001
            r = {"pid": pid, "sid": sid, "error": repr(e)[:200]}
        done[0] += 1
        if done[0] % 50 == 0:
            print(f"[think dev] {done[0]}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        return r

    with ThreadPoolExecutor(4) as ex:
        recs = list(ex.map(work, jobs))
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "qwen3-14b-think_dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"[think dev] {len(recs)} records, {sum('error' in r for r in recs)} errors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
