"""Re-suggest on the words that are left (GPU part).

After a correct guess the remaining words are always the union of the unsolved TRUE groups, so every
board a game can reach is known in advance: 4 boards of 12 words (one group solved) and 6 boards of 8
words (two solved). For each, ask the same 8B suggester, same two prompts, 3 + 3 samples, with the
prompt text adapted to the smaller board ("12 words ... exactly 3 hidden groups").
Output: out/{split}.jsonl, one record per (puzzle, remaining-word mask, prompt, seed), groups as
indices into the ORIGINAL 16-word board.

  python residual.py trainfit|dev
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

HERE = _P.results_dir(__file__)
sys.path.insert(0, str(_P.REPO))
from src import candidates as C, llm  # noqa: E402
from src.config import ROUNDS  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402
from src.pipeline import train_fit_pids  # noqa: E402

llm.CACHE_DIR = HERE / "cache" / "llm"
CFG = ROUNDS[1]
MODEL, SEEDS = CFG["suggest_model"], range(3)


def adapt(msgs, n):
    out = []
    for m in msgs:
        t = m["content"].replace("the 16 words", f"the {n} words").replace("The 16 words", f"The {n} words")
        t = t.replace("exactly 4 hidden groups", f"exactly {n // 4} hidden groups").replace("of the 16 words", f"of the {n} words")
        t = t.replace("Brainstorm 15 to 20", "Brainstorm 8 to 12" if n == 8 else "Brainstorm 12 to 16")
        out.append({**m, "content": t})
    return out


def sample(words, tag, pv, s):
    n = len(words)
    pvt = f"{pv}_{MODEL}_r{n}"
    if pv == "suggest_v3c":
        text = llm.chat(adapt(C.categories_prompt(words), n), model=MODEL, tag=tag + "_cats", prompt_version=pvt, sample=s,
                        temperature=C.TEMPERATURE, fmt=C.CATEGORY_SCHEMA, num_predict=600)
        try:
            cats = [str(c) for c in json.loads(text).get("categories", [])][:n]
        except (json.JSONDecodeError, AttributeError):
            cats = []
        text = llm.chat(adapt(C.members_prompt(words, cats), n), model=MODEL, tag=tag, prompt_version=pvt, sample=s,
                        temperature=C.TEMPERATURE, fmt=C.SUGGEST_SCHEMA)
    else:
        text = llm.chat(adapt(C.suggest_prompt(words, pv), n), model=MODEL, tag=tag, prompt_version=pvt, sample=s,
                        temperature=C.TEMPERATURE, fmt=C.SUGGEST_SCHEMA)
    return C.parse_groups(text, words, True)


def boards(p):
    for k in (1, 2):
        for solved in combinations(range(4), k):
            keep = sorted(i for l in range(4) if l not in solved for i in p.groups[l])
            yield sum(1 << i for i in keep), keep


def main():
    split = sys.argv[1]
    P = load_all()
    assert split in ("trainfit", "dev", "test", "extra")
    pids = train_fit_pids(CFG["train_fit_n"]) if split == "trainfit" else get_splits()[split]
    jobs = [(pid, mask, keep, pv, s) for pid in pids for mask, keep in boards(P[pid])
            for pv in ("suggest_v3b", "suggest_v3c") for s in SEEDS]
    t0, done = time.time(), [0]

    def work(j):
        pid, mask, keep, pv, s = j
        words = [P[pid].words[i] for i in keep]
        try:
            gs = sample(words, f"{pid}_m{mask}", pv, s)
            r = {"pid": pid, "mask": mask, "prompt": pv, "seed": s, "groups": [[[keep[i] for i in g], c] for g, c in gs]}
        except Exception as e:  # noqa: BLE001
            r = {"pid": pid, "mask": mask, "prompt": pv, "seed": s, "error": repr(e)[:200]}
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"[residual {split}] {done[0]}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        return r

    with ThreadPoolExecutor(8) as ex:
        recs = list(ex.map(work, jobs))
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"[residual {split}] {len(recs)} records, {sum('error' in r for r in recs)} errors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
