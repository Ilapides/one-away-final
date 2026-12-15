"""Figures for report.tex, drawn from saved data (no model calls). Writes figures/*.pdf and *.png.

fig_pipeline   system diagram: suggest -> score -> play, with feedback loop
fig_ladder     wins on the 350 held-out puzzles, model alone -> best combination
fig_board_*    example boards: 4x4 grid coloured by real group, guesses traced underneath
fig_control    real vs control boards (results/04_control_boards/result.json)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("figures")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
GROUP_COLS = ["#F2D46B", "#9CC47A", "#8DB4E0", "#B88BD0"]  # easiest -> hardest
INK, QUIET, ACCENT = "#222222", "#666666", "#C0392B"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------- puzzles ----------
PUZ = {}
for line in (REPO / "data/connections-data/data/all_puzzles.jsonl").read_text().splitlines():
    d = json.loads(line)
    PUZ[d["date"]] = [(c["title"], [x["content"] for x in c["cards"]]) for c in d["categories"]]


def game(pid, pol):
    return json.loads((REPO / f"results/round1/dev/{pol}/{pid}.json").read_text())["history"]


# ---------- pipeline ----------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(9, 3.15))
    ax.set_xlim(-0.05, 9.1); ax.set_ylim(0.05, 3.0); ax.axis("off")
    boxes = [
        (0.0, "Suggest", "statistical", ["Llama 3.1 8B, many attempts", "Word-similarity search",
                                         "Later: wordplay code, a 14B model"], "About 145 candidates"),
        (3.15, "Score", "learned", ["Calibrated logistic regression", "on each candidate's features"],
         "P(real group), per candidate"),
        (6.3, "Play", "symbolic, exact", ["Exact beliefs over all 2,627,625", "ways to split the 16 words"],
         "Chooses the next guess"),
    ]
    for x, name, kind, lines, out in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.85), 2.75, 1.95, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="#F4F6F8", ec="#555555", lw=1.1))
        ax.text(x + 1.375, 2.5, name, ha="center", fontsize=12.5, weight="bold", color=INK)
        ax.text(x + 1.375, 2.24, kind, ha="center", fontsize=9.5, style="italic", color=QUIET)
        for i, l in enumerate(lines):
            ax.text(x + 1.375, 1.9 - 0.25 * i, l, ha="center", fontsize=8.2, color=INK)
        ax.text(x + 1.375, 1.05, out, ha="center", fontsize=8.6, weight="bold", color=INK)
    for x0, x1 in ((2.79, 3.13), (5.94, 6.28)):
        ax.add_patch(FancyArrowPatch((x0, 1.8), (x1, 1.8), arrowstyle="-|>", mutation_scale=18, lw=1.5, color="#555555"))
    # feedback loop under the Play box
    ax.add_patch(FancyArrowPatch((8.45, 0.83), (6.95, 0.83), connectionstyle="arc3,rad=-0.55", arrowstyle="-|>",
                                 mutation_scale=14, color=ACCENT, lw=1.4))
    ax.text(6.8, 0.42, "After each guess the game answers correct, one away or wrong,\nand the beliefs are updated.",
            ha="right", va="center", fontsize=8.6, color=ACCENT)
    save(fig, "fig_pipeline")


# ---------- ladder ----------
def fig_ladder():
    # Sources: results/round1/summary_test+extra.json (model alone 6.0, greedy 11.1, best-guess 20.6);
    # results/01_model_vs_system/mix_eval.json "two models + wordplay + checker" (best combination 34.6 / 36.3).
    rows = [("Model alone", 6.0), ("System, greedy player", 11.1), ("System, best-guess player", 20.6),
            ("Best combination, best-guess", 34.6), ("Best combination, look-ahead", 36.3)]
    fig, ax = plt.subplots(figsize=(7, 2.7))
    ys = range(len(rows))[::-1]
    cols = ["#B0B0B0", "#8DB4E0", "#4A7FC1", "#2E5C99", "#1F3F6E"]
    ax.barh(list(ys), [v for _, v in rows], color=cols, height=0.62)
    for y, (lab, v) in zip(ys, rows):
        ax.text(v + 0.6, y, f"{v:g}%", va="center", fontsize=10, color=INK)
    ax.set_yticks(list(ys)); ax.set_yticklabels([r for r, _ in rows])
    ax.set_xlim(0, 42); ax.set_xlabel("Wins on the 350 held-out puzzles (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("The same 8B model wins 6% alone and 21% inside the system", loc="left", fontsize=11)
    save(fig, "fig_ladder")


# ---------- example boards ----------
def board_fig(pid, pol, name, title, highlight, n_guesses=None):
    groups = PUZ[pid]
    hist = game(pid, pol)[:n_guesses]
    word_group = {w: gi for gi, (_, ws) in enumerate(groups) for w in ws}
    fig = plt.figure(figsize=(8.6, 3.3 + 0.0))
    ax = fig.add_axes([0.0, 0.0, 0.46, 0.9]); ax.axis("off"); ax.set_xlim(0, 4); ax.set_ylim(0.65, 4.9)
    # 4x4 grid, one row per real group
    for gi, (gtitle, ws) in enumerate(groups):
        y = 3.75 - gi * 1.0
        for j, w in enumerate(sorted(ws)):
            hl = w in highlight
            ax.add_patch(FancyBboxPatch((j + 0.04, y + 0.06), 0.92, 0.62, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc=GROUP_COLS[gi], ec=ACCENT if hl else "white", lw=2.4 if hl else 1))
            ax.text(j + 0.5, y + 0.37, w, ha="center", va="center", fontsize=7.4 if len(w) > 8 else 8.2,
                    weight="bold", color=INK)
        ax.text(0.04, y + 0.74, gtitle.title() if gtitle.isupper() else gtitle, fontsize=7.6, color=QUIET)
    ax.text(0.04, 4.72, f"{title}: the real groups", fontsize=9.5, weight="bold", color=INK)
    # guesses
    gx = fig.add_axes([0.5, 0.0, 0.5, 0.9]); gx.axis("off"); gx.set_xlim(0, 5.2); gx.set_ylim(0.65, 4.9)
    gx.text(0, 4.72, "What the best-guess player submitted" if pol == "P2_map" else "What the greedy player submitted", fontsize=9.5,
            weight="bold", color=INK)
    fb_txt = {"correct": "correct", "one_away": "one away", "wrong": "wrong"}
    for k, h in enumerate(hist):
        y = 4.05 - k * 0.62
        for j, w in enumerate(h["guess"]):
            hl = w in highlight
            gx.add_patch(FancyBboxPatch((j * 0.98 + 0.02, y), 0.92, 0.46, boxstyle="round,pad=0,rounding_size=0.05",
                                        fc=GROUP_COLS[word_group[w]], ec=ACCENT if hl else "white", lw=2 if hl else 1))
            gx.text(j * 0.98 + 0.48, y + 0.23, w, ha="center", va="center", fontsize=6.6 if len(w) > 8 else 7.4,
                    color=INK)
        gx.text(4.0, y + 0.23, fb_txt[h["feedback"]], va="center", fontsize=8.5,
                color=ACCENT if h["feedback"] != "correct" else "#2E7D32", weight="bold")
    save(fig, name)


def fig_control():
    r = json.loads((REPO / "results/04_control_boards/result.json").read_text())
    real, mix = r["real dev"], r["mixed"]
    metrics = [("Wins, best-guess (%)", 100 * real["win"]["P2_map"], 100 * mix["win"]["P2_map"]),
               ("Purple groups suggested (%)", 100 * real["recall_by_colour"][3], 100 * mix["recall_by_colour"][3])]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    w = 0.36
    for i, (lab, a, b) in enumerate(metrics):
        ax.bar(i - w / 2, a, w, color="#9AA5B1", label="Real puzzles" if i == 0 else None)
        ax.bar(i + w / 2, b, w, color="#2E5C99", label="Control boards, same groups" if i == 0 else None)
        ax.text(i - w / 2, a + 1, f"{a:.0f}", ha="center", fontsize=9.5)
        ax.text(i + w / 2, b + 1, f"{b:.0f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels([m[0] for m in metrics])
    ax.set_ylim(0, 52); ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Removing deliberate decoys: 100 development boards", loc="left", fontsize=11)
    save(fig, "fig_control")


# ---------- taxonomy of misdirection ----------
def _tiles(ax, x, y, words, pid, outline=(), w=1.02, h=0.5, fs=8.2, cross=()):
    wg = {wd: gi for gi, (_, ws) in enumerate(PUZ[pid]) for wd in ws}
    for j, wd in enumerate(words):
        ec, lw = (ACCENT, 2.4) if wd in outline else ("white", 1)
        ax.add_patch(FancyBboxPatch((x + j * (w + 0.06), y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=GROUP_COLS[wg[wd]], ec=ec, lw=lw))
        ax.text(x + j * (w + 0.06) + w / 2, y + h / 2, wd, ha="center", va="center", color=INK, weight="bold",
                fontsize=fs - 1.3 if len(wd) > 8 else fs)
        if wd in cross:
            ax.plot([x + j * (w + 0.06) + 0.08, x + j * (w + 0.06) + w - 0.08], [y + 0.08, y + h - 0.08],
                    color=ACCENT, lw=1.6)


def fig_taxonomy():
    """Four kinds of misdirection, one real example each (best-guess player, development puzzles)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2))
    for ax in axes.flat:
        ax.set_xlim(0, 5); ax.set_ylim(0, 4); ax.axis("off")
    L = dict(fontsize=8.6, color=QUIET)

    def head(ax, n, name, lines):
        ax.text(0, 3.82, f"{n}. {name}", fontsize=11.5, weight="bold", color=INK, va="top")
        ax.text(0, 3.38, lines, fontsize=8.8, color=INK, va="top", linespacing=1.35)

    ax = axes[0, 0]
    head(ax, 1, "Double meaning", "One word, two senses. Its everyday sense fits a group;\nthe puzzle uses the other.")
    ax.text(0, 2.38, "Guessed (one away, three times):", **L)
    _tiles(ax, 0, 1.78, ["CLIP", "CUT", "TRIM", "PRUNE"], "2024-02-01", outline={"PRUNE"})
    ax.text(0, 1.38, "PRUNE really belongs to Wrinkly things (the dried plum):", **L)
    _tiles(ax, 0, 0.78, ["BRAIN", "PUG", "WALNUT", "PRUNE"], "2024-02-01", outline={"PRUNE"})
    ax.text(0, 0.38, "1 Feb 2024. Lost.", fontsize=8, color=QUIET, style="italic")

    ax = axes[0, 1]
    head(ax, 2, "Wordplay in disguise", "The word's real group uses its letters, sound or a missing\nword; its plain meaning fits another group.")
    ax.text(0, 2.38, "Guessed (one away, twice):", **L)
    _tiles(ax, 0, 1.78, ["GLYPH", "ICON", "SYMBOL", "LEGEND"], "2024-01-25", outline={"LEGEND"})
    ax.text(0, 1.38, "A map's legend is a key of symbols, but here LEGEND starts with LEG:", **L)
    _tiles(ax, 0, 0.78, ["HANDSOME", "HIPPO", "LIPID", "LEGEND"], "2024-01-25", outline={"LEGEND"})
    ax.text(0, 0.38, "Words beginning with body parts. 25 Jan 2024. Lost.", fontsize=8, color=QUIET, style="italic")

    ax = axes[1, 0]
    head(ax, 3, "Phantom group", "Four words that look like a group but come from two or\nmore real groups.")
    ax.text(0, 2.38, "Guessed (wrong); the system rated it 68% likely to be real:", **L)
    _tiles(ax, 0, 1.78, ["BACK", "BREAST", "CHEST", "TRUNK"], "2025-01-31")
    ax.text(0, 1.38, "Really two swimming-stroke starts and two storage containers:", **L)
    _tiles(ax, 0, 0.78, ["BACK", "BREAST", "BUTTER", "FREE"], "2025-01-31", w=0.55, fs=6.6)
    _tiles(ax, 2.6, 0.78, ["CASE", "CHEST", "CRATE", "TRUNK"], "2025-01-31", w=0.55, fs=6.6)
    ax.text(0, 0.38, "31 Jan 2025. Won after this mistake.", fontsize=8, color=QUIET, style="italic")

    ax = axes[1, 1]
    head(ax, 4, "Weak link", "A real group whose last member fits only in an unusual\nsense, so a stronger-looking word takes its place.")
    ax.text(0, 2.38, "Flavor assortment; FLIGHT (as in a flight of beers) was never tried:", **L)
    _tiles(ax, 0, 1.78, ["PLATTER", "SAMPLER", "TASTING", "FLIGHT"], "2024-09-09", outline={"FLIGHT"})
    ax.text(0, 1.38, "Tried as the fourth word instead (each one away):", **L)
    _tiles(ax, 0, 0.78, ["COMMUNITY", "SOLID", "FULL HOUSE"], "2024-09-09", cross={"COMMUNITY", "SOLID", "FULL HOUSE"})
    ax.text(0, 0.38, "9 Sep 2024. Lost.", fontsize=8, color=QUIET, style="italic")

    fig.text(0.0, -0.01, "Tile colour = the word's real group (yellow easiest, purple hardest). Red outline = the word the system put in the wrong place (panels 1, 2) or left out (panel 4).",
             fontsize=8.4, color=QUIET)
    fig.tight_layout(h_pad=1.2, w_pad=2.0)
    save(fig, "fig_taxonomy")


# ---------- rows of labelled tiles (control-board comparison, the "aha") ----------
def _rows(ax, x0, y0, rows, outline=(), unknown=()):
    """rows: [(label, [words], colour index or None)]; a row whose label is in `unknown` is drawn as unexplained."""
    for r, (label, words, ci) in enumerate(rows):
        y = y0 - r * 1.0
        bad = label in unknown
        ax.text(x0, y + 0.74, label, fontsize=8.2, color=ACCENT if bad else QUIET, weight="bold" if bad else None)
        for j, w in enumerate(words):
            hl = w in outline
            ax.add_patch(FancyBboxPatch((x0 + j + 0.04, y + 0.06), 0.92, 0.6, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc=GROUP_COLS[ci[j] if isinstance(ci, list) else ci], ec=ACCENT if hl else "white",
                                        lw=2.4 if hl else 1, ls="-"))
            ax.text(x0 + j + 0.5, y + 0.36, w, ha="center", va="center", fontsize=7.2 if len(w) > 8 else 8.2,
                    weight="bold", color=INK)


def fig_control_boys():
    real = [("Verbs in a cake recipe", ["BAKE", "BEAT", "FROST", "PREHEAT"], 0),
            ("What a heart does when excited", ["POUND", "PUMP", "RACE", "THROB"], 1),
            ("Ecclesiastical titles", ["BISHOP", "PASTOR", "POPE", "PRIOR"], 2),
            ("___ Boys  (purple)", ["BAD", "BEACH", "HARDY", "PET SHOP"], 3)]
    ctrl = [("Granola ingredients", ["HONEY", "NUTS", "OATS", "SEEDS"], 0),
            ("Be adjacent to", ["ABUT", "FLANK", "NEIGHBOR", "TOUCH"], 1),
            ("N.F.L. team member", ["COWBOY", "JET", "RAM", "RAVEN"], 2),
            ("___ Boys  (purple, unchanged)", ["BAD", "BEACH", "HARDY", "PET SHOP"], 3)]
    W, GAP, TW, TH, RH = 4.95, 1.45, 1.05, 0.56, 0.98
    fig, ax = plt.subplots(figsize=(10, 3.95))
    ax.set_xlim(-0.05, 2 * W + GAP + 0.05); ax.set_ylim(-0.2, 4.95); ax.axis("off")

    def panel(x0, title, rows, n, ok):
        ax.text(x0, 4.72, title, fontsize=10.5, weight="bold", color=INK, va="center")
        for r, (label, words, ci) in enumerate(rows):
            y = 3.45 - r * RH
            ax.text(x0, y + TH + 0.12, label, fontsize=8.6, va="bottom", color=QUIET)
            for j, w in enumerate(words):
                ax.add_patch(FancyBboxPatch((x0 + j * (TW + 0.08), y), TW, TH,
                                            boxstyle="round,pad=0,rounding_size=0.06", fc=GROUP_COLS[ci],
                                            ec=ACCENT if ci == 3 else "white", lw=2.2 if ci == 3 else 1))
                ax.text(x0 + j * (TW + 0.08) + TW / 2, y + TH / 2, w, ha="center", va="center",
                        fontsize=7.0 if len(w) > 8 else 8.2, weight="bold", color=INK)
        ax.text(x0, 0.0, f"___ Boys suggested in {n} of 6 attempts (8B model)", fontsize=9.4, va="center",
                weight="bold", color="#2E7D32" if ok else ACCENT)

    panel(0, "Real board, 8 Sep 2024", real, "0", False)
    panel(W + GAP, "Control board: other groups swapped in", ctrl, "1", True)
    save(fig, "fig_control_boys")


def fig_aha():
    lv = {"DESIRE": 0, "DRIVE": 0, "RESOLVE": 0, "WILL": 0, "HAT": 1, "SHORTS": 1, "SUNGLASSES": 1, "TEE": 1,
          "ARRAY": 2, "BATTERY": 2, "SERIES": 2, "SET": 2, "FLY": 3, "POWER": 3, "RADISH": 3, "SHOE": 3}
    before = [("Intrinsic motivators", ["DESIRE", "DRIVE", "RESOLVE", "WILL"], True),
              ("Summer gear, with SHOE fitting loosely", ["SHOE", "SHORTS", "SUNGLASSES", "TEE"], False),
              ("Collection", ["ARRAY", "BATTERY", "SERIES", "SET"], True),
              ("No label fits all four", ["HAT", "FLY", "POWER", "RADISH"], False)]
    after = [("Intrinsic motivators", ["DESIRE", "DRIVE", "RESOLVE", "WILL"], True),
             ("Summer gear", ["HAT", "SHORTS", "SUNGLASSES", "TEE"], True),
             ("Collection", ["ARRAY", "BATTERY", "SERIES", "SET"], True),
             ("Horse___  (the new label)", ["FLY", "POWER", "RADISH", "SHOE"], True)]
    moved = {"SHOE", "HAT"}
    W, GAP, TW, TH, RH = 4.95, 1.45, 1.05, 0.56, 0.98      # panel width, gap between panels, tile w/h, row height
    fig, ax = plt.subplots(figsize=(10, 3.95))
    ax.set_xlim(-0.05, 2 * W + GAP + 0.05); ax.set_ylim(-0.2, 4.95); ax.axis("off")

    def panel(x0, title, rows):
        ax.text(x0, 4.72, title, fontsize=10.5, weight="bold", color=INK, va="center")
        for r, (label, words, ok) in enumerate(rows):
            y = 3.45 - r * RH
            ax.text(x0, y + TH + 0.12, label, fontsize=8.6, va="bottom", color=QUIET if ok else ACCENT)
            for j, w in enumerate(words):
                hl = w in moved
                ax.add_patch(FancyBboxPatch((x0 + j * (TW + 0.08), y), TW, TH,
                                            boxstyle="round,pad=0,rounding_size=0.06", fc=GROUP_COLS[lv[w]],
                                            ec=ACCENT if hl else "white", lw=2.2 if hl else 1))
                ax.text(x0 + j * (TW + 0.08) + TW / 2, y + TH / 2, w, ha="center", va="center",
                        fontsize=7.0 if len(w) > 8 else 8.2, weight="bold", color=INK)
            ax.text(x0 + 4 * (TW + 0.08) + 0.12, y + TH / 2, "✓" if ok else "✗", ha="left", va="center",
                    fontsize=13, color="#2E7D32" if ok else ACCENT, weight="bold")

    panel(0, "Before: no label for four of the words", before)
    panel(W + GAP, "After: one new label, Horse___", after)
    xm, ym = W + GAP / 2, 3.45 - 1.5 * RH + TH / 2
    ax.add_patch(FancyArrowPatch((xm - 0.4, ym), (xm + 0.4, ym), arrowstyle="-|>", mutation_scale=22, lw=2.2,
                                 color=ACCENT))
    ax.text(xm, ym + 0.22, "Aha!", ha="center", va="bottom", fontsize=12, weight="bold", color=ACCENT)
    ax.text(0, 0.0, "Tile colour shows each word's real group. Outlined: SHOE and HAT, the two words that move. "
            "✓ / ✗: whether one label explains the row.", fontsize=8.4, color=QUIET, va="center")
    save(fig, "fig_aha")


if __name__ == "__main__":
    fig_pipeline()
    fig_ladder()
    board_fig("2024-04-06", "P2_map", "fig_board_shoe", "6 Apr 2024", {"SHOE"})
    board_fig("2024-05-10", "P2_map", "fig_board_spin", "10 May 2024", {"PLANT", "TOP"})
    board_fig("2024-05-10", "P1_greedy", "fig_board_spin_greedy", "10 May 2024", {"PLANT", "GLOBE"})
    fig_control()
    fig_taxonomy()
    fig_control_boys()
    fig_aha()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
