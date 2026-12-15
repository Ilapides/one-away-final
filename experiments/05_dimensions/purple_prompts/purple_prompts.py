"""Purple-focused prompt tests (llama3.1:8b, GPU). Cache kept in this folder.

  brainstorm  one prompt that asks ONLY for wordplay groups, naming each wordplay type, 3 samples
  expand      per board word, ask for common compounds/phrases containing it (1 call per word);
              intersection into groups is done offline (analyze_expand.py)

  python purple_prompts.py brainstorm dev|trainfit
  python purple_prompts.py expand dev|trainfit
Outputs JSONL in out/. Never touches the unused or final-test puzzles.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = _P.results_dir(__file__)
sys.path.insert(0, str(_P.REPO))
from src import llm  # noqa: E402
from src.candidates import SUGGEST_SCHEMA, parse_groups  # noqa: E402
from src.config import ROUNDS  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402
from src.pipeline import train_fit_pids  # noqa: E402

llm.CACHE_DIR = HERE / "cache" / "llm"
MODEL, TEMP = "llama3.1:8b", 0.8

BRAINSTORM = (
    "Here are the 16 words of a Connections puzzle:\n{board}\n\n"
    "The hardest group in these puzzles is usually wordplay, not meaning. Look ONLY for wordplay "
    "groups of exactly 4 words from this list:\n"
    "- fill in the blank: all 4 words form a common compound or phrase with the SAME missing word, "
    "placed before or after them\n"
    "- hidden word: all 4 words contain, start with or end with a member of one category\n"
    "- letter change: all 4 words become members of one category when one letter is added, removed or changed\n"
    "- sounds like: all 4 words sound like members of one category\n"
    "- double meaning: all 4 words have a second, less common meaning that they share\n"
    "Work from THIS board: for each word, think about what it could combine with, contain or sound like, "
    "then find the shared link. Check that the link really works for all 4 words. Ignore ordinary "
    "meaning-based groups. Brainstorm 10 to 15 DIFFERENT candidate groups; words may appear in several "
    "groups. Name each group's link specifically. Use the words exactly as written."
)
EXPAND_SCHEMA = {"type": "object", "properties": {"phrases": {"type": "array", "items": {"type": "string"}}},
                 "required": ["phrases"]}
EXPAND = (
    "List 25 common English compound words and two-word phrases that contain the word \"{w}\", "
    "with \"{w}\" either first or last (for example for BALL: football, eyeball, ball game, ball park, "
    "snowball, golf ball). Include idioms, brand-like and pop-culture phrases if they are common. "
    "Respond in JSON: {{\"phrases\": [\"...\"]}}"
)


def pids_for(split):
    if split == "trainfit":
        return train_fit_pids(ROUNDS[1]["train_fit_n"])
    assert split == "dev"
    return get_splits()["dev"]


def main():
    mode, split = sys.argv[1], sys.argv[2]
    P = load_all()
    pids = pids_for(split)
    out = HERE / "out" / f"{mode}_{split}.jsonl"
    out.parent.mkdir(exist_ok=True)
    t0 = time.time()
    if mode == "brainstorm":
        jobs = [(pid, s) for pid in pids for s in range(3)]

        def work(job):
            pid, s = job
            words = list(P[pid].words)
            text = llm.chat([{"role": "user", "content": BRAINSTORM.format(board=", ".join(words))}], model=MODEL,
                            tag=pid, prompt_version="purple_brainstorm_v2", sample=s, temperature=TEMP,
                            fmt=SUGGEST_SCHEMA, num_predict=2048)
            return {"pid": pid, "seed": s, "groups": [[list(g), c] for g, c in parse_groups(text, words, True)]}
    else:
        jobs = [(pid, w) for pid in pids for w in P[pid].words]

        def work(job):
            pid, w = job
            text = llm.chat([{"role": "user", "content": EXPAND.format(w=w)}], model=MODEL, tag=f"{pid}_{w}",
                            prompt_version="purple_expand_v1", sample=0, temperature=0.3, fmt=EXPAND_SCHEMA,
                            num_predict=700)
            try:
                ph = [str(x) for x in json.loads(text).get("phrases", [])]
            except (json.JSONDecodeError, AttributeError):
                ph = []
            return {"pid": pid, "word": w, "phrases": ph}
    done = [0]

    def wrap(j):
        try:
            r = work(j)
        except Exception as e:
            r = {"job": list(map(str, j)), "error": repr(e)[:200]}
        done[0] += 1
        if done[0] % 100 == 0:
            print(f"[{mode} {split}] {done[0]}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        return r

    with ThreadPoolExecutor(8) as ex:
        recs = list(ex.map(wrap, jobs))
    out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"[{mode} {split}] {len(recs)} records, {sum('error' in r for r in recs)} errors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
