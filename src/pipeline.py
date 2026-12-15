"""Stage implementations called from run_pilot.py."""
from __future__ import annotations

import json
import time

import numpy as np

from . import candidates as C
from . import llm
from .config import ROUNDS
from .data import ROOT, get_splits, load_all, train_fit_pids

CAND_DIR = ROOT / "cache" / "candidates"
RUNTIME_FILE = ROOT / "results" / "runtime.json"


def log_runtime(stage: str, seconds: float, **extra):
    RUNTIME_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(RUNTIME_FILE.read_text()) if RUNTIME_FILE.exists() else []
    data.append({"stage": stage, "seconds": round(seconds, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), **extra})
    RUNTIME_FILE.write_text(json.dumps(data, indent=1))


def cand_key(cfg: dict) -> str:
    prompts = "+".join(f"{v}x{n}" for v, n in cfg["prompts"])
    return f"{cfg['suggest_model'].replace(':', '_')}__{prompts}__parse2"


def n_samples(cfg: dict) -> int:
    return sum(n for _, n in cfg["prompts"])


def sample_jobs(cfg: dict) -> list[tuple[str, int]]:
    return [(v, i) for v, n in cfg["prompts"] for i in range(n)]


def suggest_one(p, cfg: dict) -> dict:
    """LLM samples (cached) + word embeddings for one puzzle -> raw candidate record."""
    path = CAND_DIR / cand_key(cfg) / f"{p.pid}.json"
    if path.exists():
        return json.loads(path.read_text())
    samples = [C.llm_suggest_sample(p, i, cfg["suggest_model"], v) for v, i in sample_jobs(cfg)]
    emb = C.word_embeddings(p)
    rec = {"pid": p.pid, "samples": [[[list(g), cat] for g, cat in s] for s in samples],
           "sim": np.round(emb @ emb.T, 5).tolist()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return rec


def run_suggest(split_names, round_: int = 1, workers: int = 8):
    """All (puzzle, sample) LLM calls go through one thread pool, so an Ollama server
    with OLLAMA_NUM_PARALLEL > 1 receives concurrent requests; records are then
    assembled from the cache."""
    cfg = ROUNDS[round_]
    puzzles, splits = load_all(), get_splits()
    for name in split_names:
        t0 = time.time()
        pids = train_fit_pids(cfg["train_fit_n"]) if name == "train" else splits[name]
        ps = [puzzles[pid] for pid in pids if not (CAND_DIR / cand_key(cfg) / f"{pid}.json").exists()]
        jobs = [(p, v, i) for p in ps for v, i in sample_jobs(cfg)]
        done = 0

        def work(job):
            nonlocal done
            C.llm_suggest_sample(job[0], job[2], cfg["suggest_model"], job[1])
            done += 1
            if done % 60 == 0:
                print(f"[suggest] {name}: {done}/{len(jobs)} calls ({time.time() - t0:.0f}s)", flush=True)

        llm.parallel_map(work, jobs, workers=workers)
        llm.parallel_map(lambda p: suggest_one(p, cfg), ps, workers=workers)  # cache hits + embeddings
        log_runtime(f"suggest:{name}", time.time() - t0, key=cand_key(cfg), n=len(ps))
        print(f"[suggest] {name} done in {time.time() - t0:.0f}s", flush=True)


def run_precompute():
    from .belief import get_space
    t0 = time.time()
    sp = get_space(16)
    assert len(sp.partitions) == 2_627_625
    log_runtime("precompute", time.time() - t0)


# ---------------------------------------------------------------------------------------
# Game playing
# ---------------------------------------------------------------------------------------
def _save_games(games: dict, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for pid, g in games.items():
        (out_dir / f"{pid}.json").write_text(json.dumps(g, indent=1, default=float))


def _load_games(out_dir) -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))} if out_dir.exists() else {}


def run_p0(split_names, workers: int = 8, model: str | None = None):
    from .config import P0_MODEL
    from .game import play
    from .policies import LLMOnly
    model = model or P0_MODEL
    puzzles, splits = load_all(), get_splits()
    for name in split_names:
        out = RESULTS / f"p0_{model.replace(':', '_')}" / name
        t0 = time.time()
        ps = [puzzles[pid] for pid in splits[name] if not (out / f"{pid}.json").exists()]
        done = 0

        def work(p):
            nonlocal done
            g = play(p, LLMOnly(model=model))
            _save_games({p.pid: g}, out)
            done += 1
            if done % 25 == 0:
                print(f"[p0] {name}: {done}/{len(ps)} ({time.time() - t0:.0f}s)", flush=True)

        llm.parallel_map(work, ps, workers=workers)
        log_runtime(f"p0:{name}", time.time() - t0, model=model, n=len(ps))
        games = _load_games(out)
        if name in ("test", "extra"):  # locked: results are only read in a round's test phase
            print(f"[p0] {name}: {len(games)} games saved (win rate withheld)", flush=True)
        else:
            print(f"[p0] {name}: win {np.mean([g['won'] for g in games.values()]):.3f} n={len(games)}", flush=True)


RESULTS = ROOT / "results"


def load_features(cfg, split_pids, puzzles, oracle=False):
    from .scorer import featurize
    from .subsets import sid
    feats = []
    for pid in split_pids:
        p = puzzles[pid]
        raw = json.loads((CAND_DIR / cand_key(cfg) / f"{pid}.json").read_text())
        extra = [sid(g) for g in p.groups] if oracle else ()
        feats.append(featurize(p, raw, n_samples(cfg), cfg["n_embed"], extra_ids=extra))
    return feats


def separation(f) -> float:
    """Embedding-overlap difficulty: mean within-true-group cosine minus mean
    between-group cosine. Low separation = groups blur together = hard."""
    from .subsets import sid
    within = np.mean([f.emb_mean[sid(g)] for g in f.puzzle.groups])
    label = np.zeros(16, dtype=int)
    for k, g in enumerate(f.puzzle.groups):
        label[list(g)] = k
    S = f._sim
    between = S[label[:, None] != label[None, :]].mean()
    return float(within - between)


_POLICY_ARGS = {}


def _play_worker(args):
    from .game import play
    from .policies import BeliefMAP, Greedy, Lookahead
    pol_name, puzzle, probs, tiebreak, cfg = args
    t0 = time.time()
    if pol_name == "P1_greedy":
        pol = Greedy(probs, tiebreak)
    elif pol_name in ("P2_map", "P2_oracle"):
        pol = BeliefMAP(probs, tiebreak)
    elif pol_name == "P3_lookahead":
        pol = Lookahead(probs, tiebreak, k=cfg["lookahead_k"], depth=cfg["lookahead_depth"])
    else:
        raise ValueError(pol_name)
    g = play(puzzle, pol)
    g["seconds"] = round(time.time() - t0, 3)
    return pol_name, puzzle.pid, g


POLICIES = ["P1_greedy", "P2_map", "P3_lookahead", "P2_oracle"]


def play_split(round_, split, feats, oracle_feats, scorer, cfg, workers=8):
    from concurrent.futures import ProcessPoolExecutor
    jobs = []
    for f, fo in zip(feats, oracle_feats):
        probs = scorer.group_probs(f)
        for pol in POLICIES:
            out = RESULTS / f"round{round_}" / split / pol / f"{f.puzzle.pid}.json"
            if out.exists():
                continue
            if pol == "P2_oracle":
                jobs.append((pol, f.puzzle, scorer.group_probs(fo), fo.emb_mean, cfg))
            else:
                jobs.append((pol, f.puzzle, probs, f.emb_mean, cfg))
    t0 = time.time()
    per_pol_time = {}
    with ProcessPoolExecutor(workers) as ex:
        for pol, pid, g in ex.map(_play_worker, jobs, chunksize=4):
            _save_games({pid: g}, RESULTS / f"round{round_}" / split / pol)
            per_pol_time[pol] = per_pol_time.get(pol, 0) + g["seconds"]
    for pol, sec in per_pol_time.items():
        log_runtime(f"round{round_}:{split}:{pol}", sec, n=len(feats), sec_per_puzzle=sec / max(len(feats), 1))
    print(f"[round{round_}] played {len(jobs)} games on {split} in {time.time() - t0:.0f}s", flush=True)
    return {pol: _load_games(RESULTS / f"round{round_}" / split / pol) for pol in POLICIES}


def run_round(round_: int, phase: str = "dev", workers: int = 8):
    """phase='dev': fit scorer on train, diagnostics + games on dev.
    phase='test': games on the locked test set (only after the dev phase)."""
    from . import evaluate as E
    from .belief import Belief, get_space
    from .candidates import recall
    from .scorer import GroupScorer, evaluate
    from .subsets import sid
    cfg = ROUNDS[round_]
    puzzles, splits = load_all(), get_splits()
    out_dir = RESULTS / f"round{round_}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train = load_features(cfg, train_fit_pids(cfg["train_fit_n"]), puzzles)
    scorer = GroupScorer().fit(train)
    log_runtime(f"round{round_}:fit_scorer", time.time() - t0)
    split = phase
    feats = load_features(cfg, splits[split], puzzles)
    oracle = load_features(cfg, splits[split], puzzles, oracle=True)
    for f in feats:
        f._sim = np.asarray(json.loads((CAND_DIR / cand_key(cfg) / f"{f.puzzle.pid}.json").read_text())["sim"])

    # --- diagnostics ------------------------------------------------------------------
    diag = {"config": cfg, "eps": scorer.eps, "train_miss_rate": scorer.miss_rate}
    for name, fs in (("train", train), (split, feats)):
        hits = np.array([recall(f.puzzle, f.ids) for f in fs])  # (n, 4) by difficulty level
        llm_hits = np.array([recall(f.puzzle, f.cands.llm_votes) for f in fs])
        emb_hits = np.array([recall(f.puzzle, f.cands.emb_rank) for f in fs])
        diag[f"recall_{name}"] = {"overall": float(hits.mean()), "by_level": hits.mean(0).tolist(),
                                  "llm_only": float(llm_hits.mean()), "emb_only": float(emb_hits.mean()),
                                  "all4_present": float(hits.all(1).mean()),
                                  "cands_per_puzzle": float(np.mean([len(f.ids) for f in fs]))}
    diag[f"scorer_{split}"] = evaluate(scorer, feats)
    diag["scorer_train"] = {k: v for k, v in evaluate(scorer, train).items() if k != "reliability"}
    # difficulty buckets: terciles of embedding separation, thresholds fit on dev
    dev_feats = feats if split == "dev" else load_features(cfg, splits["dev"], puzzles)
    for f in dev_feats:
        if not hasattr(f, "_sim"):
            f._sim = np.asarray(json.loads((CAND_DIR / cand_key(cfg) / f"{f.puzzle.pid}.json").read_text())["sim"])
    cuts = np.percentile([separation(f) for f in dev_feats], [100 / 3, 200 / 3]).tolist()
    bucket = {f.puzzle.pid: ("hard" if separation(f) < cuts[0] else "medium" if separation(f) < cuts[1] else "easy")
              for f in feats}
    diag["bucket_cuts"] = cuts
    # posterior mass of the true partition before the first guess
    sp = get_space(16)
    ptrue = {}
    for f in feats:
        b = Belief(sp, scorer.group_probs(f))
        ptrue[f.puzzle.pid] = b.prob_of([sid(g) for g in f.puzzle.groups])
    diag["p_true_partition"] = {"median": float(np.median(list(ptrue.values()))),
                                "mean": float(np.mean(list(ptrue.values())))}

    # --- games ------------------------------------------------------------------------
    games = play_split(round_, split, feats, oracle, scorer, cfg, workers)
    pids = [f.puzzle.pid for f in feats]
    p0 = _load_games(RESULTS / "p0_llama3.1_8b" / split)
    if p0 and all(p in p0 for p in pids):  # only when P0 covers the whole split
        games["P0_llm"] = p0
    else:
        print(f"[round{round_}] P0 incomplete on {split} ({len(p0)}/{len(pids)}); excluded from summary", flush=True)
    pids_all = [p for p in pids if all(p in g for g in games.values())]
    summary = {pol: E.summarize(g, pids_all) for pol, g in games.items()}
    by_bucket = {pol: {b: E.mean_ci([games[pol][p]["won"] for p in pids_all if bucket[p] == b])
                       for b in ("easy", "medium", "hard")} for pol in games}
    # win rate if the mistake budget were m (P1/P2 do not depend on the budget)
    budget = {pol: {m: float(np.mean([games[pol][p]["won"] and games[pol][p]["mistakes"] < m for p in pids_all]))
                    for m in (1, 2, 3, 4)} for pol in games}
    diffs = {}
    for a in ("P2_map", "P3_lookahead"):
        diffs[f"{a} - P1_greedy"] = E.paired_diff(games[a], games["P1_greedy"], pids_all)
        for b in ("easy", "medium", "hard"):
            sub = [p for p in pids_all if bucket[p] == b]
            diffs[f"{a} - P1_greedy | {b}"] = E.paired_diff(games[a], games["P1_greedy"], sub)
    if "P0_llm" in games:
        for a in ("P1_greedy", "P2_map", "P3_lookahead"):
            diffs[f"{a} - P0_llm"] = E.paired_diff(games[a], games["P0_llm"], pids_all)
    result = {"split": split, "n": len(pids_all), "diag": diag, "summary": summary, "by_bucket": by_bucket,
              "budget": budget, "diffs": diffs, "bucket_counts": {b: sum(bucket[p] == b for p in pids_all)
                                                                  for b in ("easy", "medium", "hard")}}
    (out_dir / f"summary_{split}.json").write_text(json.dumps(result, indent=1, default=float))

    # --- figures ----------------------------------------------------------------------
    figs = ROOT / "figures"
    figs.mkdir(exist_ok=True)
    order = [p for p in ("P0_llm", "P1_greedy", "P2_map", "P3_lookahead", "P2_oracle") if p in summary]
    E.fig_win_by_policy([(p, summary[p]["win"]) for p in order], figs / f"round{round_}_{split}_win_by_policy.png",
                        f"Round {round_} {split} (n={len(pids_all)}): win rate by policy")
    E.fig_win_by_bucket({p: by_bucket[p] for p in ("P1_greedy", "P2_map", "P3_lookahead")}, ["easy", "medium", "hard"],
                        figs / f"round{round_}_{split}_win_by_bucket.png",
                        f"Round {round_} {split}: win rate by embedding-separation bucket")
    E.fig_true_partition_hist(list(ptrue.values()), figs / f"round{round_}_{split}_p_true_partition.png",
                              f"Round {round_} {split}: prior mass on the true partition")
    print_summary(result)
    return result


def print_summary(r):
    from .evaluate import fmt_ci
    print(f"== {r['split']} n={r['n']} ==")
    d = r["diag"]
    print(f"recall {d['recall_' + r['split']]}")
    print(f"scorer {r['split']}: AUC {d['scorer_' + r['split']]['auc']:.3f} ECE {d['scorer_' + r['split']]['ece']:.4f}"
          f" eps {d['eps']:.2e}  p_true median {d['p_true_partition']['median']:.2e}")
    for pol, s in r["summary"].items():
        print(f"{pol:14s} win {fmt_ci(s['win'])}  mistakes {fmt_ci(s['mistakes'], False)}  groups {fmt_ci(s['groups'], False)}"
              f"  buckets " + " ".join(f"{b}:{r['by_bucket'][pol][b][0]*100:.0f}" for b in ("easy", "medium", "hard")))
    for k, v in r["diffs"].items():
        print(f"  {k:32s} {fmt_ci(v)}")


def pooled_summary(round_: int, split_names=("test", "extra")) -> dict:
    """Decision-rule quantities on the union of several evaluated splits (paired bootstrap)."""
    from . import evaluate as E
    pols = POLICIES + ["P0_llm"]
    games = {p: {} for p in pols}
    for split in split_names:
        for pol in POLICIES:
            games[pol].update(_load_games(RESULTS / f"round{round_}" / split / pol))
        games["P0_llm"].update(_load_games(RESULTS / "p0_llama3.1_8b" / split))
    splits = get_splits()
    pids = [p for s in split_names for p in splits[s]]
    assert all(p in games[pol] for pol in pols for p in pids), "missing games"
    summary = {pol: E.summarize(games[pol], pids) for pol in pols}
    diffs = {f"{a} - {b}": E.paired_diff(games[a], games[b], pids)
             for a, b in [("P2_map", "P1_greedy"), ("P3_lookahead", "P1_greedy"), ("P2_map", "P0_llm"),
                          ("P3_lookahead", "P0_llm"), ("P1_greedy", "P0_llm")]}
    out = {"splits": list(split_names), "n": len(pids), "summary": summary, "diffs": diffs}
    (RESULTS / f"round{round_}" / f"summary_{'+'.join(split_names)}.json").write_text(json.dumps(out, indent=1))
    print(f"== pooled {'+'.join(split_names)} n={len(pids)} ==")
    for pol, s in summary.items():
        print(f"{pol:14s} win {E.fmt_ci(s['win'])}")
    for k, v in diffs.items():
        print(f"  {k:28s} {E.fmt_ci(v)}")
    return out
