"""Shared pieces for the screen of candidate improvements (dev only).

Baseline (the solver every candidate is compared against): 8B 9+9 samples + 14B 9+9 samples + code wordplay
candidates, no checker features; GroupScorer refit on the 120 train-fit puzzles; players best-guess (BeliefMAP)
and look-ahead (Lookahead, k=12, depth=2). Every candidate is refit and replayed the same way.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

RUNS = _P.RESULTS
HERE = (_P.RESULTS / "06_candidate_improvements")
DATA = HERE / "data"
for p in ((_P.EXP / "shared"), (_P.RESULTS / "05_dimensions/checker"), _P.REPO):
    sys.path.insert(0, str(p))
import mix350 as M  # noqa: E402
import stack  # noqa: E402
from samples_to_wins import CFG, P, S, SAMP, load_samples  # noqa: E402
from src.belief import Belief, get_space  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.game import CORRECT, ONE_AWAY, play  # noqa: E402
from src.pipeline import train_fit_pids  # noqa: E402
from src.policies import BeliefMAP, Lookahead  # noqa: E402
from src.scorer import GroupScorer  # noqa: E402
from src.subsets import MASKS, N_SUBSETS, sid  # noqa: E402

PLAYERS = ("best-guess", "look-ahead")
TP = train_fit_pids(CFG["train_fit_n"])
DP = S["dev"]


def base_feats():
    """(train-fit features, dev features) for the baseline setting."""
    Lt, Qt = load_samples(SAMP / "llama3.1-8b_trainfit_s0-8.jsonl"), load_samples(SAMP / "qwen2.5-14b_trainfit_s0-8.jsonl")
    Ld, Qd = load_samples(SAMP / "llama3.1-8b_dev_s0-8.jsonl"), load_samples(SAMP / "qwen2.5-14b_dev_s0-8.jsonl")
    return M.feats(TP, Lt, Qt, 9, 9, stack.wp_cands("train")), M.feats(DP, Ld, Qd, 9, 9, stack.wp_cands("dev"))


def make_policy(player, probs, tb, mixin=None, **kw):
    if player == "best-guess":
        cls = BeliefMAP if mixin is None else type("M", (mixin, BeliefMAP), {})
        return cls(probs, tb, **kw)
    cls = Lookahead if mixin is None else type("L", (mixin, Lookahead), {})
    return cls(probs, tb, k=CFG["lookahead_k"], depth=CFG["lookahead_depth"], **kw)


def _worker(args):
    player, puzzle, probs, tb, mixin, kw = args
    pol = make_policy(player, probs, tb, mixin, **kw)
    g = play(puzzle, pol)
    g["extra"] = getattr(pol, "stats", {})
    return player, puzzle.pid, g


def play_all(jobs):
    """jobs: (player, puzzle, probs, tiebreak, mixin_or_None, kwargs) -> {player: {pid: game}}"""
    out = {}
    with ProcessPoolExecutor(4) as ex:
        for player, pid, g in ex.map(_worker, jobs, chunksize=2):
            out.setdefault(player, {})[pid] = g
    return out


def recall(feats):
    r = np.array([[sid(t) in set(int(i) for i in f.ids) for t in f.puzzle.groups] for f in feats], float)
    return {"all": float(r.mean()), "purple": float(r[:, 3].mean())}


def summarise(name, games, base_games, feats, extra=None):
    res = {"run": name, "n_puzzles": len(DP), "recall": recall(feats) if feats is not None else None}
    for pl in PLAYERS:
        res[pl] = {"win": float(np.mean([games[pl][p]["won"] for p in DP])),
                   "groups_solved": float(np.mean([games[pl][p]["groups_solved"] for p in DP]))}
        if base_games is not None:
            d = paired_diff(games[pl], base_games[pl], DP)
            res[pl]["diff_vs_baseline"] = {"diff": d[0], "lo": d[1], "hi": d[2]}
    if base_games is not None:
        res["passes_inclusion_rule"] = bool(res["best-guess"]["win"] >= np.mean([base_games["best-guess"][p]["won"] for p in DP]))
    res.update(extra or {})
    return res


def save(name, res):
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float), flush=True)
