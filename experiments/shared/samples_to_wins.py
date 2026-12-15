"""Does extra recall turn into wins? (CPU; uses existing 9+9 samples on train-fit and dev)

For k in (3, 6, 9) samples per prompt: rebuild candidates from the first k seeds of each prompt
(pilot order: v3b s0..k-1, then v3c s0..k-1; embeddings from the pilot record), refit the scorer on
the 120 train-fit puzzles at the same k, and play P1/P2/P3 on dev. k = 3 must reproduce the
committed pilot dev games (checked). Reports paired win differences vs k = 3, prior mass on the
true partition, ranks of newly found true groups, all-four-present share, candidates per board,
and a board-level check of outcomes where 9+9 found a true group 3+3 missed.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HOME = _P.REPO
sys.path.insert(0, str(_P.REPO))
from src.belief import Belief, get_space  # noqa: E402
from src.config import ROUNDS  # noqa: E402
from src.data import get_splits, load_all  # noqa: E402
from src.evaluate import paired_diff  # noqa: E402
from src.pipeline import CAND_DIR, _play_worker, cand_key, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer, featurize  # noqa: E402
from src.subsets import sid  # noqa: E402

CFG = ROUNDS[1]
P, S = load_all(), get_splits()
SAMP = _P.SAMPLES
POLS = ("P1_greedy", "P2_map", "P3_lookahead")
KS = (3, 6, 9)


def load_samples(path):
    d = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        d[(r["pid"], r["prompt"], r["seed"])] = [(tuple(g), c) for g, c in r.get("groups", [])]
    return d


def feats_at(pids, samples, k):
    out = []
    for pid in pids:
        raw = json.loads((CAND_DIR / cand_key(CFG) / f"{pid}.json").read_text())
        smp = [samples[(pid, v, s)] for v in ("suggest_v3b", "suggest_v3c") for s in range(k)]
        out.append(featurize(P[pid], {"samples": smp, "sim": raw["sim"]}, 2 * k, CFG["n_embed"]))
    return out


def main():
    train_s = load_samples(SAMP / "llama3.1-8b_trainfit_s0-8.jsonl")
    dev_s = load_samples(SAMP / "llama3.1-8b_dev_s0-8.jsonl")
    tpids, dpids = train_fit_pids(CFG["train_fit_n"]), S["dev"]
    sp = get_space(16)
    res, games, cands = {}, {}, {}
    for k in KS:
        tr = feats_at(tpids, train_s, k)
        scorer = GroupScorer().fit(tr)
        dv = feats_at(dpids, dev_s, k)
        probs = {f.puzzle.pid: scorer.group_probs(f) for f in dv}
        cands[k] = {f.puzzle.pid: set(int(i) for i in f.ids) for f in dv}
        jobs = [(pol, f.puzzle, probs[f.puzzle.pid], f.emb_mean, CFG) for f in dv for pol in POLS]
        with ProcessPoolExecutor(4) as ex:
            g = {}
            for pol, pid, gm in ex.map(_play_worker, jobs, chunksize=2):
                g.setdefault(pol, {})[pid] = gm
        games[k] = g
        ptrue, ranks, all4, nc, wrong = [], {}, [], [], []
        for f in dv:
            pid = f.puzzle.pid
            true_ids = [sid(t) for t in f.puzzle.groups]
            ptrue.append(Belief(sp, probs[pid]).prob_of(true_ids))
            pr = probs[pid]
            order = {int(i): r + 1 for r, i in enumerate(sorted(f.ids, key=lambda i: -pr[i]))}
            for t in true_ids:
                if t in order:
                    ranks[(pid, t)] = order[t]
            all4.append(all(t in cands[k][pid] for t in true_ids))
            nc.append(len(f.ids))
            wrong.append(sum(1 for i in f.ids if i not in true_ids))
        res[k] = {"win": {pol: float(np.mean([g[pol][p]["won"] for p in dpids])) for pol in POLS},
                  "scorer_eps": scorer.eps, "p_true_median": float(np.median(ptrue)),
                  "all4_share": float(np.mean(all4)), "cands_per_board": float(np.mean(nc)),
                  "wrong_cands_per_board": float(np.mean(wrong)), "_ranks": ranks}
        print(k, {kk: v for kk, v in res[k].items() if kk != "_ranks"}, flush=True)

    # reproduction check: k = 3 vs committed pilot dev games
    repro = {}
    for pol in POLS:
        d = (_P.REPO / "results/round1/dev") / pol
        com = {f.stem: json.loads(f.read_text())["won"] for f in d.glob("*.json")}
        repro[pol] = sum(com[p] == games[3][pol][p]["won"] for p in dpids) / len(dpids)
    diffs = {f"{pol} k{k} - k3": paired_diff(games[k][pol], games[3][pol], dpids) for pol in POLS for k in KS if k != 3}
    diffs.update({f"P2_map - P1_greedy k{k}": paired_diff(games[k]["P2_map"], games[k]["P1_greedy"], dpids) for k in KS})
    # newly found true groups: candidates at 9 but not at 3; their rank at 9
    new = [(p, t) for p in dpids for t in [sid(x) for x in P[p].groups] if t in cands[9][p] and t not in cands[3][p]]
    new_ranks = [res[9]["_ranks"][x] for x in new if x in res[9]["_ranks"]]
    old_ranks = [r for x, r in res[9]["_ranks"].items() if x not in set(new)]
    boards_new = sorted({p for p, _ in new})
    flips = {pol: {"lose->win": sum((not games[3][pol][p]["won"]) and games[9][pol][p]["won"] for p in boards_new),
                   "win->lose": sum(games[3][pol][p]["won"] and not games[9][pol][p]["won"] for p in boards_new),
                   "groups_solved_change": float(np.mean([games[9][pol][p]["groups_solved"] - games[3][pol][p]["groups_solved"] for p in boards_new]))}
             for pol in POLS}
    other = [p for p in dpids if p not in set(boards_new)]
    flips_other = {pol: {"lose->win": sum((not games[3][pol][p]["won"]) and games[9][pol][p]["won"] for p in other),
                         "win->lose": sum(games[3][pol][p]["won"] and not games[9][pol][p]["won"] for p in other)} for pol in POLS}
    out = {"per_k": {k: {kk: v for kk, v in r.items() if kk != "_ranks"} for k, r in res.items()},
           "repro_k3_vs_committed": repro, "diffs": diffs,
           "new_true_groups": len(new), "new_rank_median": float(np.median(new_ranks)) if new_ranks else None,
           "new_in_top10": float(np.mean([r <= 10 for r in new_ranks])) if new_ranks else None,
           "old_rank_median": float(np.median(old_ranks)),
           "boards_with_new": len(boards_new), "flips_on_boards_with_new": flips, "flips_on_other_boards": flips_other}
    _P.results_dir(__file__).joinpath("samples_to_wins.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "per_k"}, indent=1, default=float))


if __name__ == "__main__":
    main()
