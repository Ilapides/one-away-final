"""Paired bootstrap statistics and figures."""
from __future__ import annotations

import os

import numpy as np

from .data import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache" / "mpl"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_BOOT = 10_000
BOOT_SEED = 12345


def boot_idx(n: int, seed: int = BOOT_SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(N_BOOT, n))


def mean_ci(x, idx=None) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    idx = boot_idx(len(x)) if idx is None else idx
    b = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summarize(games: dict[str, dict], pids: list[str]) -> dict:
    """games: pid -> game log. Returns win rate etc. with CIs (bootstrap over puzzles)."""
    idx = boot_idx(len(pids))
    won = [games[p]["won"] for p in pids]
    return {"n": len(pids), "win": mean_ci(won, idx),
            "mistakes": mean_ci([games[p]["mistakes"] for p in pids], idx),
            "groups": mean_ci([games[p]["groups_solved"] for p in pids], idx)}


def paired_diff(a: dict, b: dict, pids: list[str]) -> tuple[float, float, float]:
    """Win-rate difference a - b with a paired bootstrap CI (same resampled puzzles)."""
    d = np.array([float(a[p]["won"]) - float(b[p]["won"]) for p in pids])
    return mean_ci(d, boot_idx(len(pids)))


def fmt_ci(t, pct=True) -> str:
    m, lo, hi = t
    k = 100 if pct else 1
    return f"{m * k:.1f} [{lo * k:.1f}, {hi * k:.1f}]" if pct else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def fig_win_by_policy(rows: list[tuple[str, tuple]], path, title):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    names = [r[0] for r in rows]
    m = np.array([r[1][0] for r in rows]) * 100
    lo = np.array([r[1][1] for r in rows]) * 100
    hi = np.array([r[1][2] for r in rows]) * 100
    ax.bar(names, m, color="#4C72B0", width=0.6)
    ax.errorbar(names, m, yerr=[m - lo, hi - m], fmt="none", ecolor="black", capsize=4)
    for i, v in enumerate(m):
        ax.text(i, hi[i] + 1, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_ylabel("win rate (%)  [95% bootstrap CI]")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, max(hi.max() + 8, 20))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_win_by_bucket(data: dict[str, dict[str, tuple]], buckets: list[str], path, title):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    pols = list(data)
    x = np.arange(len(buckets))
    wdt = 0.8 / len(pols)
    for j, pol in enumerate(pols):
        m = np.array([data[pol][b][0] for b in buckets]) * 100
        lo = np.array([data[pol][b][1] for b in buckets]) * 100
        hi = np.array([data[pol][b][2] for b in buckets]) * 100
        xs = x + (j - (len(pols) - 1) / 2) * wdt
        ax.bar(xs, m, wdt, label=pol)
        ax.errorbar(xs, m, yerr=[m - lo, hi - m], fmt="none", ecolor="black", capsize=3, lw=0.8)
    ax.set_xticks(x, buckets)
    ax.set_ylabel("win rate (%)")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_true_partition_hist(probs: list[float], path, title):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    p = np.clip(np.asarray(probs), 1e-30, 1)
    ax.hist(np.log10(p), bins=40, color="#55A868")
    ax.axvline(np.log10(1 / 2_627_625), color="gray", ls="--", lw=1, label="uniform (1/2,627,625)")
    ax.set_xlabel("log10 P(true partition) before first guess")
    ax.set_ylabel("puzzles")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
