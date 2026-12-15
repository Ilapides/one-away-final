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
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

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

# ---------- shared style for board figures ----------
# All sizes are in inches and the figures are placed in the report at natural size, so text is the same size in
# every board figure. Tile colour is always the word's real group (yellow easiest, purple hardest); nothing else
# is encoded by colour except the small status dots (green correct, amber one away, red wrong).
TW, TH, TG = 0.60, 0.29, 0.05          # tile width, tile height, gap between tiles
PW = 4 * TW + 3 * TG                   # panel width
LAB = 0.20                             # label line above each row of tiles
ROW = LAB + TH + 0.09                  # row pitch
PGAP = 0.45                            # gap between side-by-side panels
FS_TILE, FS_LAB, FS_TITLE, FS_NOTE = 7.4, 8.0, 9.5, 8.0
LAB_INK = "#3D3D3D"
STATUS = {"correct": "#2E7D32", "one_away": "#E09B00", "wrong": "#C62828"}
STATUS_WORD = {"correct": "correct", "one_away": "one away", "wrong": "wrong"}
_BOLD = FontProperties(family="DejaVu Sans", weight="bold")


M = 0.06                               # margin around every figure
_REG = FontProperties(family="DejaVu Sans")
OVERFLOW = []


def canvas(w, h):
    fig = plt.figure(figsize=(w + 2 * M, h + 2 * M))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-M, w + M); ax.set_ylim(h + M, -M); ax.axis("off")
    return fig, ax


def text_w(s, size, bold=False):
    return TextPath((0, 0), s, size=size, prop=_BOLD if bold else _REG).get_extents().width / 72


def check(s, size, maxw, bold=False):
    if maxw and text_w(s, size, bold) > maxw + 1e-6:
        OVERFLOW.append(f"{s!r} is {text_w(s, size, bold):.2f} in, limit {maxw:.2f}")


def wrap(s, size, maxw):
    lines, cur = [], ""
    for word in s.split():
        nxt = f"{cur} {word}".strip()
        if cur and text_w(nxt, size) > maxw:
            lines.append(cur); cur = word
        else:
            cur = nxt
    return lines + [cur]


def save_exact(fig, name):
    """No tight bounding box: the figure size is the layout size, so fonts keep their point sizes."""
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220)
    plt.close(fig)


def _fit(word, size, maxw):
    while size > 5.6 and TextPath((0, 0), word, size=size, prop=_BOLD).get_extents().width / 72 > maxw:
        size -= 0.2
    return size


def levels(pid):
    return {w: gi for gi, (_, ws) in enumerate(PUZ[pid]) for w in ws}


def tile(ax, x, y, word, level):
    ax.add_patch(FancyBboxPatch((x, y), TW, TH, boxstyle="round,pad=0,rounding_size=0.035", fc=GROUP_COLS[level],
                                ec="none"))
    ax.text(x + TW / 2, y + TH / 2, word, ha="center", va="center", fontsize=_fit(word, FS_TILE, TW - 0.08),
            weight="bold", color=INK)


def label(ax, x, y, text, status=None, color=LAB_INK, size=FS_LAB, maxw=PW, **kw):
    if status:
        ax.add_patch(Circle((x + 0.04, y), 0.033, color=STATUS[status], lw=0))
        x += 0.11; maxw -= 0.11
    check(text, size, maxw)
    ax.text(x, y, text, fontsize=size, color=color, va="center", **kw)


def row(ax, x, y, text, words, lv, status=None):
    """A labelled row of four tiles; y is the top of the label line."""
    label(ax, x, y + 0.08, text, status)
    for j, w in enumerate(words):
        tile(ax, x + j * (TW + TG), y + LAB, w, lv[w])


def title(ax, x, y, text, size=FS_TITLE, maxw=PW):
    check(text, size, maxw, bold=True)
    ax.text(x, y, text, fontsize=size, weight="bold", color=INK, va="center")


def guess_rows(ax, x, y, hist, lv, notes=None):
    for k, h in enumerate(hist):
        note = (notes or {}).get(k + 1, "")
        row(ax, x, y + k * ROW, f"Guess {k + 1} · {STATUS_WORD[h['feedback']]}{note}", h["guess"], lv, h["feedback"])


def fig_board_spin():
    pid = "2024-05-10"; lv = levels(pid)
    names = ["Chutzpah", "Accessories for dog walking", "Things that spin", "Lead singers of ’70s rock bands"]
    W = 2 * PW + PGAP
    n = max(len(game(pid, "P1_greedy")), len(game(pid, "P2_map")))
    H = 1.0 + 0.3 + n * ROW
    fig, ax = canvas(W, H)
    title(ax, 0, 0.14, "The real groups (10 May 2024)")
    for gi, nm in enumerate(names):
        x, y = (gi % 2) * (PW + PGAP), 0.42 + (gi // 2) * 0.24
        ax.add_patch(FancyBboxPatch((x, y - 0.075), 0.26, 0.15, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=GROUP_COLS[gi], ec="none"))
        label(ax, x + 0.34, y, nm)
    for c, (pol, head, notes) in enumerate((
            ("P1_greedy", "Greedy player · lost", {2: " (ruled out by guess 1)"}),
            ("P2_map", "Best-guess player · won", {5: " (PLANT swapped for TOP)"}))):
        x = c * (PW + PGAP)
        title(ax, x, 1.0, head)
        guess_rows(ax, x, 1.17, game(pid, pol), lv, notes)
    save_exact(fig, "fig_board_spin")


def fig_board_shoe():
    pid = "2024-04-06"; lv = levels(pid)
    names = ["Intrinsic motivators", "Summer gear", "Collection", "Horse___"]
    W, H = 2 * PW + PGAP, 0.3 + 4 * ROW
    fig, ax = canvas(W, H)
    title(ax, 0, 0.14, "The real groups (6 Apr 2024)")
    for gi, (nm, (_, ws)) in enumerate(zip(names, PUZ[pid])):
        row(ax, 0, 0.31 + gi * ROW, nm, sorted(ws), lv)
    x = PW + PGAP
    title(ax, x, 0.14, "Best-guess player · lost")
    guess_rows(ax, x, 0.31, game(pid, "P2_map"), lv, {2: ", without HAT", 3: ", without SHORTS", 4: ", without TEE"})
    save_exact(fig, "fig_board_shoe")


def fig_taxonomy():
    panels = [
        ("1  Double meaning", "2024-02-01",
         "One word, two senses: its everyday sense fits one group, and the puzzle uses the other.",
         ("Guessed", ["CLIP", "CUT", "TRIM", "PRUNE"], "one_away"),
         [("Make shorter", ["CLIP", "CUT", "TRIM", "PARE"]), ("Wrinkly things", ["BRAIN", "PUG", "WALNUT", "PRUNE"])],
         "1 Feb 2024 · PRUNE kept in 3 guesses · lost"),
        ("2  Wordplay in disguise", "2024-01-25",
         "Its real group uses the word’s letters or sound, while its meaning points to another group.",
         ("Guessed", ["GLYPH", "ICON", "SYMBOL", "LEGEND"], "one_away"),
         [("Pictograph", ["GLYPH", "ICON", "SYMBOL", "CHARACTER"]),
          ("Words beginning with body parts", ["HANDSOME", "HIPPO", "LIPID", "LEGEND"])],
         "25 Jan 2024 · LEGEND kept in 2 guesses · lost"),
        ("3  Phantom group", "2025-01-31",
         "Four words that look like a group but come from two different real groups.",
         ("Guessed (rated 68% likely)", ["BACK", "BREAST", "CHEST", "TRUNK"], "wrong"),
         [("Starts of swimming strokes", ["BACK", "BREAST", "BUTTER", "FREE"]),
          ("Storage containers", ["CASE", "CRATE", "CHEST", "TRUNK"])],
         "31 Jan 2025 · won after this mistake"),
        ("4  Weak link", "2024-09-09",
         "A real group whose last member fits only in an unusual sense, so another word looks better.",
         ("Guessed", ["PLATTER", "SAMPLER", "TASTING", "COMMUNITY"], "one_away"),
         [("Flavor assortment", ["PLATTER", "SAMPLER", "TASTING", "FLIGHT"]),
          ("Sitcoms", ["BLOSSOM", "COACH", "FULL HOUSE", "COMMUNITY"])],
         "9 Sep 2024 · FLIGHT never tried · lost"),
    ]
    PH = 0.62 + 3 * ROW + 0.22
    W, H = 2 * PW + PGAP, 2 * PH + 0.3
    fig, ax = canvas(W, H)
    for i, (head, pid, defn, (glab, gw, gst), real, foot) in enumerate(panels):
        lv = levels(pid)
        x, y = (i % 2) * (PW + PGAP), (i // 2) * (PH + 0.3)
        title(ax, x, y + 0.12, head)
        if len(wrap(defn, 7.8, PW)) > 2:
            OVERFLOW.append(f"definition longer than two lines: {defn!r}")
        for k, line in enumerate(wrap(defn, 7.8, PW)):
            label(ax, x, y + 0.33 + k * 0.15, line, color=INK, size=7.8)
        row(ax, x, y + 0.62, f"{glab} · {STATUS_WORD[gst]}", gw, lv, gst)
        for k, (nm, ws) in enumerate(real):
            row(ax, x, y + 0.62 + (k + 1) * ROW, nm, ws, lv)
        label(ax, x, y + 0.62 + 3 * ROW + 0.08, foot, color=LAB_INK, size=7.6, style="italic")
    save_exact(fig, "fig_taxonomy")


def fig_control_boys():
    real = [("Verbs in a cake recipe", ["BAKE", "BEAT", "FROST", "PREHEAT"]),
            ("What a heart does when excited", ["POUND", "PUMP", "RACE", "THROB"]),
            ("Ecclesiastical titles", ["BISHOP", "PASTOR", "POPE", "PRIOR"]),
            ("___ Boys", ["BAD", "BEACH", "HARDY", "PET SHOP"])]
    ctrl = [("Granola ingredients", ["HONEY", "NUTS", "OATS", "SEEDS"]),
            ("Be adjacent to", ["ABUT", "FLANK", "NEIGHBOR", "TOUCH"]),
            ("N.F.L. team member", ["COWBOY", "JET", "RAM", "RAVEN"]),
            ("___ Boys (unchanged)", ["BAD", "BEACH", "HARDY", "PET SHOP"])]
    W, H = 2 * PW + PGAP, 0.3 + 4 * ROW + 0.3
    fig, ax = canvas(W, H)
    for c, (head, rows, n, st) in enumerate((("Real board (8 Sep 2024)", real, 0, "wrong"),
                                            ("Control board (groups swapped)", ctrl, 1, "correct"))):
        x = c * (PW + PGAP)
        title(ax, x, 0.14, head)
        for gi, (nm, ws) in enumerate(rows):
            row(ax, x, 0.31 + gi * ROW, nm, ws, {w: gi for w in ws})
        label(ax, x, 0.31 + 4 * ROW + 0.12, f"___ Boys suggested in {n} of 6 attempts", st, color=INK)
    save_exact(fig, "fig_control_boys")


def fig_aha():
    pid = "2024-04-06"; lv = levels(pid)
    before = [("Intrinsic motivators", ["DESIRE", "DRIVE", "RESOLVE", "WILL"], "correct"),
              ("Summer gear, but SHOE fits only loosely", ["SHORTS", "SUNGLASSES", "TEE", "SHOE"], "wrong"),
              ("Collection", ["ARRAY", "BATTERY", "SERIES", "SET"], "correct"),
              ("No label fits these four", ["FLY", "POWER", "RADISH", "HAT"], "wrong")]
    after = [("Intrinsic motivators", ["DESIRE", "DRIVE", "RESOLVE", "WILL"], "correct"),
             ("Summer gear", ["SHORTS", "SUNGLASSES", "TEE", "HAT"], "correct"),
             ("Collection", ["ARRAY", "BATTERY", "SERIES", "SET"], "correct"),
             ("Horse___, the new label", ["FLY", "POWER", "RADISH", "SHOE"], "correct")]
    gap = 0.8
    W, H = 2 * PW + gap, 0.3 + 4 * ROW
    fig, ax = canvas(W, H)
    for c, (head, rows) in enumerate((("Before: no label fits four words", before),
                                      ("After adding one label, Horse___", after))):
        x = c * (PW + gap)
        title(ax, x, 0.14, head)
        for gi, (nm, ws, st) in enumerate(rows):
            label(ax, x, 0.31 + gi * ROW + 0.08, nm, st)
            for j, w in enumerate(ws):
                tile(ax, x + j * (TW + TG), 0.31 + gi * ROW + LAB, w, lv[w])
    ym = 0.31 + 1.5 * ROW + LAB
    ax.add_patch(FancyArrowPatch((PW + 0.14, ym + 0.12), (PW + gap - 0.14, ym + 0.12), arrowstyle="-|>",
                                 mutation_scale=16, lw=1.8, color=INK))
    ax.text(PW + gap / 2, ym - 0.08, "Aha!", ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    save_exact(fig, "fig_aha")


# ---------- pipeline ----------
def fig_pipeline():
    W, H = 6.3, 2.15
    fig, ax = canvas(W, H)
    g, g2 = 0.18, 0.55
    w = (W - 2 * g - g2) / 4
    xs = [0, w + g, 2 * (w + g), 3 * w + 2 * g + g2]
    stages = [
        ("Suggest", "statistical", "#2E7D73", ["Language models,", "word similarity,", "wordplay code"], "≈145 candidates"),
        ("Score", "learned", "#3F5AA8", ["Logistic regression", "on each candidate’s", "features"], "P(real) per group"),
        ("Play", "symbolic, exact", "#37474F", ["Rules out every split", "that contradicts", "an answer"], "Picks the next guess"),
        ("Game", "the puzzle", "#8A6A3F", ["Answers each guess:", "correct, one away", "or wrong"], "Four mistakes max"),
    ]
    top, hh, bh = 0.0, 0.32, 2.12
    for x, (name, kind, col, lines, out) in zip(xs, stages):
        ax.add_patch(FancyBboxPatch((x, top), w, bh, boxstyle="round,pad=0,rounding_size=0.06", fc="white",
                                    ec="#C3C8CF", lw=1.0))
        ax.add_patch(FancyBboxPatch((x, top), w, hh, boxstyle="round,pad=0,rounding_size=0.06", fc=col, ec="none"))
        ax.add_patch(Rectangle((x, top + hh - 0.08), w, 0.08, fc=col, ec="none"))
        check(name, 9.5, w - 0.2, bold=True)
        ax.text(x + w / 2, top + hh / 2, name, color="white", fontsize=9.5, weight="bold", va="center", ha="center")
        ax.text(x + w / 2, top + hh + 0.15, kind, color=LAB_INK, fontsize=7.4, style="italic", va="center", ha="center")
        for k, l in enumerate(lines):
            check(l, 7.3, w - 0.14)
            ax.text(x + w / 2, top + 1.36 + k * 0.155, l, ha="center", va="center", fontsize=7.3, color=INK)
        check(out, 7.6, w - 0.1, bold=True)
        ax.text(x + w / 2, top + 1.93, out, ha="center", va="center", fontsize=7.6, weight="bold", color=INK)
    cy = top + 0.93                                            # centre of the illustration band
    x0 = xs[0] + (w - (4 * 0.15 + 3 * 0.03)) / 2
    for r, cols in enumerate(([1, 1, 1, 3], [2, 2, 2, 2], [0, 3, 0, 0])):
        for j, ci in enumerate(cols):
            ax.add_patch(FancyBboxPatch((x0 + j * 0.18, cy - 0.26 + r * 0.19), 0.15, 0.14,
                                        boxstyle="round,pad=0,rounding_size=0.02", fc=GROUP_COLS[ci], ec="none"))
    for r, v in enumerate((0.86, 0.41, 0.12)):
        y = cy - 0.19 + r * 0.19
        ax.add_patch(Rectangle((xs[1] + 0.2, y - 0.055), 0.7 * v, 0.11, fc="#B8C3E3", ec="none"))
        ax.text(xs[1] + 0.2 + 0.7 * v + 0.05, y, f"{v:.2f}", fontsize=7, color=INK, va="center")
    ax.text(xs[2] + w / 2, cy - 0.07, "2,627,625", ha="center", va="center", fontsize=12, weight="bold", color="#37474F")
    ax.text(xs[2] + w / 2, cy + 0.17, "possible solutions", ha="center", va="center", fontsize=7.3, color=INK)
    order = [2, 0, 3, 1, 1, 3, 0, 2, 0, 2, 1, 3, 3, 1, 2, 0]
    gx0 = xs[3] + (w - (4 * 0.15 + 3 * 0.03)) / 2
    for k, ci in enumerate(order):
        ax.add_patch(FancyBboxPatch((gx0 + (k % 4) * 0.18, cy - 0.33 + (k // 4) * 0.17), 0.15, 0.13,
                                    boxstyle="round,pad=0,rounding_size=0.02", fc=GROUP_COLS[ci], ec="none"))
    for a_ in (0, 1):
        ax.add_patch(FancyArrowPatch((xs[a_] + w + 0.02, cy), (xs[a_ + 1] - 0.02, cy), arrowstyle="-|>",
                                     mutation_scale=13, lw=1.4, color="#555555"))
    xa, xb = xs[2] + w + 0.03, xs[3] - 0.03
    ax.add_patch(FancyArrowPatch((xa, cy - 0.12), (xb, cy - 0.12), arrowstyle="-|>", mutation_scale=13, lw=1.4,
                                 color="#555555"))
    ax.add_patch(FancyArrowPatch((xb, cy + 0.2), (xa, cy + 0.2), arrowstyle="-|>", mutation_scale=13, lw=1.4,
                                 color="#555555"))
    ax.text((xa + xb) / 2, cy - 0.25, "guess", ha="center", va="center", fontsize=7.3, color=INK)
    ax.text((xa + xb) / 2, cy + 0.33, "answer", ha="center", va="center", fontsize=7.3, color=INK)
    save_exact(fig, "fig_pipeline")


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

if __name__ == "__main__":
    fig_pipeline()
    fig_ladder()
    fig_board_spin()
    fig_board_shoe()
    fig_control()
    fig_taxonomy()
    fig_control_boys()
    fig_aha()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
    print("text too wide:", OVERFLOW or "none")
