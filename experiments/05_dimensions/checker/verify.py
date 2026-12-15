"""Checker run (GPU): the LLM checks the top-K candidate groups of each board.

For each board, the current scorer (pilot logistic regression, 3+3 samples) ranks the candidates;
the top K go to the LLM one at a time, with the full board, at temperature 0:
  "Do these four words share a specific connection? Name it, then list EVERY board word that fits it,
   and rate your confidence."
This gives two signals the current features lack: whether all four words really fit a named category,
and how many OTHER board words also fit it (5+ fitting words = a decoy category built around a
red-herring word). analyze.py turns them into scorer features.

  python verify.py MODEL SPLIT [K] [pilot|stack]   SPLIT = trainfit | dev | test | extra
Writes out/{model}_{split}.jsonl. Never touches the unused or final-test puzzles.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = _P.results_dir(__file__)
sys.path.insert(0, str(_P.REPO))
from src import llm  # noqa: E402
from src.config import ROUNDS  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402
from src.pipeline import load_features, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer  # noqa: E402
from src.subsets import MASKS  # noqa: E402

llm.CACHE_DIR = HERE / "cache" / "llm"
CFG = ROUNDS[1]
PROMPT = (
    "These are the 16 words of a word-grouping puzzle:\n{board}\n\n"
    "Someone proposes this group of four: {group}.\n"
    "1. What is the most specific connection that all four of these words share? It can be about meaning, "
    "or wordplay (a word that can go before or after each, hidden words, sounds, spelling). If there is no "
    "real shared connection, say \"none\".\n"
    "2. List EVERY word from the 16 that fits that connection, including words outside the proposed four.\n"
    "3. Rate from 1 to 5 how confident you are that the four proposed words, and only they, share it.\n"
    "Respond in JSON: {{\"connection\": \"...\", \"fits\": [\"...\"], \"confidence\": 1}}"
)
SCHEMA = {"type": "object", "properties": {"connection": {"type": "string"},
          "fits": {"type": "array", "items": {"type": "string"}}, "confidence": {"type": "integer"}},
          "required": ["connection", "fits", "confidence"]}


def top_candidates_stack(split, k):
    """candidates from the stacked setting (9+9 samples + code wordplay), ranked by its own scorer"""
    sys.path.insert(0, str((_P.EXP / "shared")))
    import stack
    scorer = GroupScorer().fit(stack.feats("trainfit"))
    out = []
    for f in stack.feats(split):
        pr = scorer.predict(f)
        for j in np.argsort(-pr)[:k]:
            sid = int(f.ids[j])
            out.append((f.puzzle.pid, list(f.puzzle.words), sid, [f.puzzle.words[b] for b in range(16) if MASKS[sid] >> b & 1]))
    return out


def top_candidates_mix(split, k):
    """candidates from the two-model setting (8B 9+9 + 14B 9+9 + code wordplay), ranked by its own scorer"""
    sys.path.insert(0, str((_P.EXP / "shared")))
    import mix350 as M, stack
    from samples_to_wins import SAMP, load_samples
    from src.pipeline import train_fit_pids as tfp
    def fs(sp):
        if sp == "trainfit":
            pids, L, Q = tfp(CFG["train_fit_n"]), load_samples(SAMP / "llama3.1-8b_trainfit_s0-8.jsonl"), load_samples(SAMP / "qwen2.5-14b_trainfit_s0-8.jsonl")
            return M.feats(pids, L, Q, 9, 9, stack.wp_cands("train"))
        L, Q = load_samples(SAMP / f"llama3.1-8b_{sp}_s0-8.jsonl"), load_samples(SAMP / f"qwen2.5-14b_{sp}_s0-8.jsonl")
        return M.feats(get_splits()[sp], L, Q, 9, 9, stack.wp_cands(sp))
    scorer = GroupScorer().fit(fs("trainfit"))
    out = []
    for f in fs(split):
        pr = scorer.predict(f)
        for j in np.argsort(-pr)[:k]:
            sid = int(f.ids[j])
            out.append((f.puzzle.pid, list(f.puzzle.words), sid, [f.puzzle.words[b] for b in range(16) if MASKS[sid] >> b & 1]))
    return out


def top_candidates(split, k):
    P, S = load_all(), get_splits()
    scorer = GroupScorer().fit(load_features(CFG, train_fit_pids(CFG["train_fit_n"]), P))
    pids = train_fit_pids(CFG["train_fit_n"]) if split == "trainfit" else S[split]
    out = []
    for f in load_features(CFG, pids, P):
        pr = scorer.predict(f)
        for j in np.argsort(-pr)[:k]:
            sid = int(f.ids[j])
            words = [f.puzzle.words[b] for b in range(16) if MASKS[sid] >> b & 1]
            out.append((f.puzzle.pid, list(f.puzzle.words), sid, words))
    return out


def main():
    model, split = sys.argv[1], sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    setting = sys.argv[4] if len(sys.argv) > 4 else "pilot"
    jobs = {"pilot": top_candidates, "stack": top_candidates_stack, "mix": top_candidates_mix}[setting](split, k)
    tag = "" if setting == "pilot" else f"_{setting}"
    out = HERE / "out" / f"{model.replace(':', '-').replace('/', '_')}_{split}{tag}.jsonl"
    out.parent.mkdir(exist_ok=True)
    t0, done = time.time(), [0]

    def work(job):
        pid, board, sid, words = job
        try:
            text = llm.chat([{"role": "user", "content": PROMPT.format(board=", ".join(board), group=", ".join(words))}],
                            model=model, tag=f"{pid}_{sid}", prompt_version="verify_v1", temperature=0.0,
                            fmt=SCHEMA, num_predict=300)
            d = json.loads(text)
            r = {"pid": pid, "sid": sid, "connection": str(d.get("connection", "")),
                 "fits": [str(x) for x in d.get("fits", [])], "confidence": d.get("confidence")}
        except Exception as e:  # noqa: BLE001
            r = {"pid": pid, "sid": sid, "error": repr(e)[:200]}
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"[{model} {split}] {done[0]}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        return r

    with ThreadPoolExecutor(8) as ex:
        recs = list(ex.map(work, jobs))
    out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"[{model} {split}] {len(recs)} records, {sum('error' in r for r in recs)} errors, "
          f"{time.time() - t0:.0f}s -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
