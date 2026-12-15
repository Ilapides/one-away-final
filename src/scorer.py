"""Group scorer: P(candidate is a true group), plus the non-candidate baseline ε."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .candidates import CandidateSet, build_candidates, subset_cohesion
from .data import Puzzle
from .subsets import MASKS, N_SUBSETS, sid

GENERIC = re.compile(r"^(group|category|misc\w*|other|others|random|remaining|leftover\w*|unknown|none|"
                     r"words?|various|unrelated|n/?a|\?+|-+)?\s*\d*$", re.I)

FEATURES_V1 = ["llm_vote_frac", "llm_mentions_log", "llm_coherent", "emb_mean", "emb_min", "emb_pct",
               "src_llm", "src_emb", "src_both", "n_overlap3", "n_overlap3_llm"]


def coherent(cat: str) -> bool:
    c = cat.strip()
    return len(c) >= 3 and not GENERIC.match(c)


@dataclass
class PuzzleFeatures:
    """Everything the scorer and policies need for one puzzle."""
    puzzle: Puzzle
    cands: CandidateSet
    emb_mean: np.ndarray   # (1820,)
    emb_min: np.ndarray    # (1820,)
    ids: np.ndarray        # candidate subset ids
    X: np.ndarray          # (len(ids), n_features)
    y: np.ndarray          # 1 if true group


def featurize(p: Puzzle, raw: dict, n_samples: int, n_embed: int, extra_ids=()) -> PuzzleFeatures:
    sim = np.asarray(raw["sim"])
    emb_mean, emb_min = subset_cohesion(sim)
    samples = [[(tuple(g), cat) for g, cat in s] for s in raw["samples"][:n_samples]]
    cs = build_candidates(p, samples, emb_mean, n_embed)
    for i in extra_ids:  # oracle diagnostic: treat as if the embedding list were long enough
        cs.emb_rank.setdefault(int(i), int((emb_mean > emb_mean[i]).sum()))
    ids = np.array(cs.ids, dtype=np.int64)
    pct = (np.argsort(np.argsort(-emb_mean)) / N_SUBSETS)  # 0 = most cohesive subset on board
    llm_ids = np.array(sorted(cs.llm_votes), dtype=np.int64)
    rows = []
    for i in ids:
        ov_all = np.bitwise_count(MASKS[ids] & MASKS[i]) == 3
        ov_llm = (np.bitwise_count(MASKS[llm_ids] & MASKS[i]) == 3) if len(llm_ids) else np.zeros(0, bool)
        v = cs.llm_votes.get(i, 0)
        rows.append([
            v / n_samples,
            np.log1p(cs.llm_mentions.get(i, 0)),
            float(any(coherent(c) for c in cs.llm_cats.get(i, []))),
            emb_mean[i], emb_min[i], pct[i],
            float(v > 0), float(i in cs.emb_rank), float(v > 0 and i in cs.emb_rank),
            float(ov_all.sum()), float(sum(cs.llm_votes[j] for j in llm_ids[ov_llm])) / n_samples,
        ])
    true_ids = {sid(g) for g in p.groups}
    y = np.array([int(i in true_ids) for i in ids])
    return PuzzleFeatures(p, cs, emb_mean, emb_min, ids, np.array(rows, dtype=np.float64), y)


class GroupScorer:
    def __init__(self):
        base = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        self.model = CalibratedClassifierCV(base, method="sigmoid", cv=5)
        self.eps = None

    def fit(self, feats: list[PuzzleFeatures]):
        X = np.vstack([f.X for f in feats])
        y = np.concatenate([f.y for f in feats])
        self.model.fit(X, y)
        # ε: probability that a given NON-candidate subset is a true group, i.e. the number
        # of true groups missing from the candidate set divided by the number of
        # non-candidate subsets, pooled over train (add-one smoothed so ε > 0).
        missing = sum(4 - f.y.sum() for f in feats)
        noncand = sum(N_SUBSETS - len(f.ids) for f in feats)
        self.eps = (missing + 1) / (noncand + 2)
        self.miss_rate = missing / (4 * len(feats))
        return self

    def predict(self, f: PuzzleFeatures) -> np.ndarray:
        return self.model.predict_proba(f.X)[:, 1] if len(f.ids) else np.zeros(0)

    def group_probs(self, f: PuzzleFeatures) -> np.ndarray:
        """Probability for all 1820 subsets: scorer for candidates, ε otherwise."""
        probs = np.full(N_SUBSETS, self.eps)
        probs[f.ids] = np.clip(self.predict(f), 1e-6, 1 - 1e-6)
        return probs


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def evaluate(scorer: GroupScorer, feats: list[PuzzleFeatures]) -> dict:
    p = np.concatenate([scorer.predict(f) for f in feats])
    y = np.concatenate([f.y for f in feats])
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
    reliability = [(float(p[idx == b].mean()), float(y[idx == b].mean()), int((idx == b).sum()))
                   for b in range(10) if (idx == b).any()]
    return {"auc": float(roc_auc_score(y, p)), "ece": ece(p, y), "n": int(len(y)), "pos_rate": float(y.mean()),
            "reliability": reliability}
