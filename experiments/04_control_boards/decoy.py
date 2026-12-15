"""Decoy experiment (the Only Connect ablation, inside our pipeline).

Mixed boards: each takes its yellow group from one dev puzzle, green from a second, blue from a third
and purple from a fourth, so no word was chosen by the editor to mislead about the other groups.
Words are shuffled. Same pipeline as the pilot (llama3.1:8b 3+3 samples, nomic embeddings, scorer fit
on the 120 train-fit puzzles, P1/P2/P3). Compare wins and recall with the real dev puzzles (21% P2).

  python decoy.py build      # boards.json (CPU)
  python decoy.py suggest    # LLM samples + embeddings (GPU), cand/{pid}.json
  python decoy.py play       # CPU, result.json
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, random, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = _P.results_dir(__file__)
sys.path.insert(0, str(_P.REPO))
from src import candidates as C, llm  # noqa: E402
from src.config import ROUNDS  # noqa: E402
from src.data import Puzzle, get_splits, load_all  # noqa: E402
from src.pipeline import _play_worker, load_features, n_samples, sample_jobs, separation, train_fit_pids  # noqa: E402
from src.scorer import GroupScorer, featurize  # noqa: E402
from src.subsets import sid  # noqa: E402

llm.CACHE_DIR = HERE / "cache" / "llm"
llm.EMB_CACHE_DIR = HERE / "cache" / "emb"
CFG, POLS = ROUNDS[1], ("P1_greedy", "P2_map", "P3_lookahead")
N, SEED = 100, 20261206


def build():
    P, S = load_all(), get_splits()
    dev = S["dev"]
    rng = random.Random(SEED)
    boards = []
    while len(boards) < N:
        src = rng.sample(dev, 4)
        groups = [[P[src[l]].words[i] for i in P[src[l]].groups[l]] for l in range(4)]
        words = [w for g in groups for w in g]
        if len(set(words)) < 16:
            continue
        order = list(range(16)); rng.shuffle(order)
        board = [words[i] for i in order]
        idx = [tuple(sorted(board.index(w) for w in g)) for g in groups]
        boards.append({"pid": f"mix-{len(boards):03d}", "words": board, "groups": idx,
                       "titles": [P[src[l]].titles[l] for l in range(4)], "sources": src})
    (HERE / "boards.json").write_text(json.dumps(boards, indent=1))
    print(len(boards), "boards")


def puzzles():
    return [Puzzle(b["pid"], tuple(b["words"]), tuple(tuple(g) for g in b["groups"]), tuple(b["titles"]))
            for b in json.loads((HERE / "boards.json").read_text())]


def suggest():
    out = HERE / "cand"; out.mkdir(exist_ok=True)

    def one(p):
        f = out / f"{p.pid}.json"
        if f.exists():
            return
        samples = [C.llm_suggest_sample(p, i, CFG["suggest_model"], v) for v, i in sample_jobs(CFG)]
        emb = C.word_embeddings(p)
        f.write_text(json.dumps({"pid": p.pid, "samples": [[[list(g), c] for g, c in s] for s in samples],
                                 "sim": np.round(emb @ emb.T, 5).tolist()}))
        return p.pid
    with ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(one, puzzles())):
            if k % 20 == 0:
                print("suggest", k, flush=True)
    print("suggest done", flush=True)


def play():
    P, S = load_all(), get_splits()
    scorer = GroupScorer().fit(load_features(CFG, train_fit_pids(CFG["train_fit_n"]), P))
    res = {}
    for name, feats in (("real dev", load_features(CFG, S["dev"], P)),
                        ("mixed", [featurize(p, json.loads((HERE / "cand" / f"{p.pid}.json").read_text()), n_samples(CFG), CFG["n_embed"]) for p in puzzles()])):
        if name == "mixed":
            for f in feats:
                f._sim = np.asarray(json.loads((HERE / "cand" / f"{f.puzzle.pid}.json").read_text())["sim"])
        jobs = [(pol, f.puzzle, scorer.group_probs(f), f.emb_mean, CFG) for f in feats for pol in POLS]
        g = {}
        with ProcessPoolExecutor(4) as ex:
            for pol, pid, gm in ex.map(_play_worker, jobs, chunksize=2):
                g.setdefault(pol, {})[pid] = gm
        rec = np.mean([[sid(t) in set(int(i) for i in f.ids) for t in f.puzzle.groups] for f in feats], 0)
        sep = [separation(f) for f in feats] if name == "mixed" else None
        res[name] = {"n": len(feats), "recall_by_colour": rec.round(3).tolist(),
                     "win": {pol: float(np.mean([x["won"] for x in g[pol].values()])) for pol in POLS},
                     "groups_solved_mean": {pol: float(np.mean([x["groups_solved"] for x in g[pol].values()])) for pol in POLS},
                     "separation_median": float(np.median(sep)) if sep else None}
        print(name, res[name], flush=True)
    (HERE / "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"build": build, "suggest": suggest, "play": play}[sys.argv[1]]()
