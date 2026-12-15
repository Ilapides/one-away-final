"""P2L: belief MAP with LLM-guided one-away repair (needs Ollama; cache kept in this folder).

After a "one away" on guess g, ask llama3.1:8b (3 seeded samples, temperature 0.8) which word of g
is the odd one out and which remaining board word completes the group. Each answer that names a
valid single swap is a vote; swap s gets p'(s) = max(p(s), beta * votes(s) / n_samples), and the
live posterior is re-weighted (as in p2r.py). Everything else is P2_map.

  python p2l.py train BETA   # 120 scorer-fit train puzzles (tuning)
  python p2l.py dev BETA     # dev, P2 vs P2L, paired bootstrap (inclusion check)
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = _P.results_dir(__file__)
sys.path.insert(0, str(HERE))
import p2r  # noqa: E402  (puts ~/oneaway on sys.path)
from src import llm  # noqa: E402
from src.belief import ONE_AWAY, logit  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.game import play  # noqa: E402
from src.pipeline import load_features  # noqa: E402
from src.policies import BeliefMAP, _valid_mask  # noqa: E402
from src.subsets import MASKS, SUBSETS  # noqa: E402

llm.CACHE_DIR = HERE / "cache" / "llm"   # keep new responses out of ~/oneaway/cache
MODEL, N_S, TEMP = "llama3.1:8b", 3, 0.8
SCHEMA = {"type": "object", "properties": {"odd_one_out": {"type": "string"}, "replacement": {"type": "string"},
                                           "category": {"type": "string"}},
          "required": ["odd_one_out", "replacement", "category"]}


def prompt(guess_words, other_words):
    return [{"role": "user", "content": (
        "We are playing NYT Connections. The board hides groups of four words that share a category.\n"
        f"We guessed these four words: {', '.join(guess_words)}.\n"
        "The game said ONE AWAY: exactly three of them belong to one true group, and the fourth does not.\n"
        f"The true group's fourth word is one of these remaining words: {', '.join(other_words)}.\n"
        "Think about wordplay as well as meaning (hidden words, sounds, prefixes, ___ + word).\n"
        "Answer in JSON: which guessed word is the odd one out, which remaining word replaces it, "
        "and the category of the corrected group.")}]


class LLMRepairMAP(BeliefMAP):
    name = "P2L_llm_repair"

    def __init__(self, probs, tiebreak, puzzle, beta=0.8):
        super().__init__(probs, tiebreak)
        self.puzzle, self.beta, self.calls = puzzle, beta, []

    def observe(self, state, g, fb):
        super().observe(state, g, fb)
        if fb != ONE_AWAY:
            return
        words = self.puzzle.words
        gw = [words[i] for i in SUBSETS[g]]
        others = [words[i] for i in state.remaining_words if i not in SUBSETS[g]]
        ok = _valid_mask(state)
        idx = {w.upper(): i for i, w in enumerate(words)}
        votes = {}
        for s in range(N_S):
            text = llm.chat(prompt(gw, others), model=MODEL, tag=f"{self.puzzle.pid}_g{g}", prompt_version="repair_v1",
                            sample=s, temperature=TEMP, fmt=SCHEMA, num_predict=200)
            try:
                a = json.loads(text)
                out_i, in_i = idx.get(str(a["odd_one_out"]).strip().upper()), idx.get(str(a["replacement"]).strip().upper())
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                out_i = in_i = None
            valid = out_i in SUBSETS[g] and in_i is not None and in_i not in SUBSETS[g]
            if valid:
                m = (int(MASKS[g]) & ~(1 << out_i)) | (1 << in_i)
                sw = int(np.flatnonzero(MASKS == m)[0])
                if ok[sw]:
                    votes[sw] = votes.get(sw, 0) + 1
            self.calls.append(valid)
        if not votes:
            return
        sw = np.array(list(votes))
        q = self.beta * np.array([votes[i] for i in sw]) / N_S
        p_old = self.probs[sw]
        p_new = np.maximum(p_old, q)
        d = np.zeros(len(self.probs))
        d[sw] = logit(p_new) - logit(p_old)
        b = self.belief
        b.logw = b.logw + d[b.parts].sum(1)
        b._normalize()


def _game(args):
    kind, f, probs, beta = args
    pol = BeliefMAP(probs, f.emb_mean) if kind == "P2" else LLMRepairMAP(probs, f.emb_mean, f.puzzle, beta)
    g = play(f.puzzle, pol)
    h = g["history"]
    oa = sum(a["feedback"] == ONE_AWAY for a in h[:-1])
    rep = sum(a["feedback"] == ONE_AWAY and b["feedback"] == "correct" for a, b in zip(h, h[1:]))
    return f.puzzle.pid, {"won": g["won"], "mistakes": g["mistakes"], "groups": g["groups_solved"], "oa": oa,
                          "rep": rep, "valid_answers": sum(getattr(pol, "calls", [])), "llm_calls": len(getattr(pol, "calls", []))}


def run(feats, scorer, kind, beta):
    with ThreadPoolExecutor(4) as ex:
        return dict(ex.map(_game, [(kind, f, scorer.group_probs(f), beta) for f in feats]))


def main():
    mode, beta = sys.argv[1], float(sys.argv[2])
    puzzles, splits, scorer, train = p2r.setup()
    feats = train if mode == "train" else load_features(p2r.CFG, splits["dev"], puzzles)
    a, b = run(feats, scorer, "P2", beta), run(feats, scorer, "P2L", beta)
    pids = sorted(a)
    out = {"split": mode, "beta": beta, "P2": p2r.summ(a), "P2L": p2r.summ(b),
           "P2L_minus_P2": paired_diff(b, a, pids),
           "llm_valid_rate": sum(v["valid_answers"] for v in b.values()) / max(sum(v["llm_calls"] for v in b.values()), 1),
           "games": {"P2": a, "P2L": b}}
    print({k: v for k, v in out.items() if k != "games"}, flush=True)
    (HERE / f"p2l_{mode}_b{beta}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
