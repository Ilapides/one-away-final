"""Re-suggest on the remaining words: the player (CPU). Needs out/{trainfit,dev}.jsonl from residual.py.

Residual scorer: for a remaining-word board M (12 or 8 words), every subset inside M that is a
full-board candidate or was suggested on M gets features = the 11 full-board features (zeros if it was
not a full-board candidate) + 4 residual features (vote share among the 6 residual samples, log
mentions, has a real category name, board size 12 vs 8). Calibrated logistic regression fit on the 120
train-fit puzzles' residual boards. Subsets inside M with no candidate get the train-fit miss rate.

Players: after each correct guess, if the remaining words are a precomputed board, the player swaps in
the residual probabilities, rebuilds its belief from them and replays every feedback so far
(feedback acts as hard constraints, so the replay is exact). Compared with the same players without
re-suggestion on dev (paired bootstrap).
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = _P.results_dir(__file__)
sys.path.insert(0, str(_P.REPO))
from src import candidates as C  # noqa: E402
from src.belief import Belief, get_space  # noqa: E402
from src.config import ROUNDS  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.game import CORRECT, play  # noqa: E402
from src.pipeline import load_features, train_fit_pids  # noqa: E402
from src.policies import BeliefMAP, Lookahead  # noqa: E402
from src.scorer import GroupScorer, coherent  # noqa: E402
from src.subsets import MASKS, N_SUBSETS, sid  # noqa: E402

CFG = ROUNDS[1]
P, S = load_all(), get_splits()


def residual_samples(split):
    d = defaultdict(list)
    for line in (HERE / "out" / f"{split}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "error" not in r:
            d[(r["pid"], r["mask"])].append([(tuple(g), c) for g, c in r["groups"]])
    return d


def rows_for(f, mask, samples):
    """-> subset ids inside mask, feature matrix, labels"""
    cs = C.build_candidates(f.puzzle, samples, f.emb_mean, 0)
    full = {int(i): k for k, i in enumerate(f.ids)}
    inside = [i for i in set(full) | set(cs.llm_votes) if MASKS[i] & ~mask == 0]
    n = max(1, len(samples))
    X, y = [], []
    true_ids = {sid(g) for g in f.puzzle.groups}
    for i in inside:
        base = f.X[full[i]] if i in full else np.zeros(f.X.shape[1])
        v = cs.llm_votes.get(i, 0)
        X.append(np.concatenate([base, [v / n, np.log1p(cs.llm_mentions.get(i, 0)),
                                        float(any(coherent(c) for c in cs.llm_cats.get(i, []))),
                                        float(bin(mask).count("1") == 12)]]))
        y.append(int(i in true_ids))
    return inside, np.array(X).reshape(len(inside), -1), np.array(y)


def boards(p):
    from itertools import combinations
    for k in (1, 2):
        for solved in combinations(range(4), k):
            yield sum(1 << i for l in range(4) if l not in solved for i in p.groups[l])


class Resuggest:
    """Mixin: swap in residual probabilities after a correct guess, rebuild the belief, replay feedback."""

    def __init__(self, *a, table=None, **k):
        super().__init__(*a, **k)
        self.table, self.base = table or {}, self.probs

    def start(self, state):
        self.probs = self.base
        super().start(state)
        self.seen = []

    def observe(self, state, g, fb):
        self.seen.append((g, fb))
        super().observe(state, g, fb)
        if fb == CORRECT:
            mask = sum(1 << i for i in state.remaining_words)
            if mask in self.table:
                self.probs = self.table[mask]
                self.belief = Belief(get_space(16), self.probs)
                for gg, ff in self.seen:
                    self.belief.update(gg, ff)


class RMAP(Resuggest, BeliefMAP):
    pass


class RLook(Resuggest, Lookahead):
    pass


def _worker(args):
    name, puzzle, probs, tb, table = args
    if name == "P2_map":
        pol = BeliefMAP(probs, tb)
    elif name == "P2_resuggest":
        pol = RMAP(probs, tb, table=table)
    elif name == "P3_lookahead":
        pol = Lookahead(probs, tb, k=CFG["lookahead_k"], depth=CFG["lookahead_depth"])
    else:
        pol = RLook(probs, tb, table=table, k=CFG["lookahead_k"], depth=CFG["lookahead_depth"])
    return name, puzzle.pid, play(puzzle, pol)


def main():
    tp, dp = train_fit_pids(CFG["train_fit_n"]), S["dev"]
    rt, rd = residual_samples("trainfit"), residual_samples("dev")
    ftr, fdv = load_features(CFG, tp, P), load_features(CFG, dp, P)
    scorer = GroupScorer().fit(ftr)
    Xs, ys, miss, nonc = [], [], 0, 0
    for f in ftr:
        for m in boards(f.puzzle):
            ids, X, y = rows_for(f, m, rt.get((f.puzzle.pid, m), []))
            Xs.append(X); ys.append(y)
            n_in = sum(1 for i in range(N_SUBSETS) if MASKS[i] & ~m == 0)
            miss += (bin(m).count("1") // 4) - y.sum(); nonc += n_in - len(ids)
    rmodel = CalibratedClassifierCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), method="sigmoid", cv=5)
    rmodel.fit(np.vstack(Xs), np.concatenate(ys))
    eps = (miss + 1) / (nonc + 2)
    jobs, recall = [], {"12": [], "8": []}
    for f in fdv:
        probs = scorer.group_probs(f)
        table = {}
        for m in boards(f.puzzle):
            ids, X, y = rows_for(f, m, rd.get((f.puzzle.pid, m), []))
            p = probs.copy()
            inside = np.array([MASKS[i] & ~m == 0 for i in range(N_SUBSETS)])
            p[inside] = eps
            if len(ids):
                p[ids] = np.clip(rmodel.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
            table[m] = p
            recall[str(bin(m).count("1"))].append(float(y.sum()) / (bin(m).count("1") // 4))
        for name in ("P2_map", "P2_resuggest", "P3_lookahead", "P3_resuggest"):
            jobs.append((name, f.puzzle, probs, f.emb_mean, table))
    g = defaultdict(dict)
    with ProcessPoolExecutor(4) as ex:
        for name, pid, gm in ex.map(_worker, jobs, chunksize=2):
            g[name][pid] = gm
    res = {"win": {k: float(np.mean([x["won"] for x in v.values()])) for k, v in g.items()},
           "groups_solved": {k: float(np.mean([x["groups_solved"] for x in v.values()])) for k, v in g.items()},
           "residual_recall": {k: float(np.mean(v)) for k, v in recall.items()},
           "diff": {"P2": paired_diff(g["P2_resuggest"], g["P2_map"], dp), "P3": paired_diff(g["P3_resuggest"], g["P3_lookahead"], dp)}}
    (HERE / "residual_play_dev.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
