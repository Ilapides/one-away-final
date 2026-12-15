"""Figures for report.tex, drawn from saved data (no model calls). Writes figures/*.pdf and *.png.

fig_pipeline   system diagram: suggest -> score -> play, with feedback loop
fig_ladder     wins on the 350 held-out puzzles, model alone -> best combination
fig_board_*    example boards: 4x4 grid coloured by real group, guesses traced underneath
fig_control    real vs control boards (results/04_control_boards/result.json)
"""
import json
import os
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

from matplotlib.texmanager import TexManager

REPO = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("figures")
OUT.mkdir(exist_ok=True)
# All figure text is typeset by LaTeX in the report's own font (Latin Modern), so figures match the body text.
# texstub/ holds an empty type1ec.sty: matplotlib asks for it, but lmodern makes it unnecessary.
os.environ["TEXINPUTS"] = f"{Path(__file__).with_name('texstub')}:" + os.environ.get("TEXINPUTS", "")
plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.size": 9,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{textcomp}"
                           r"\newcommand{\blank}{\rule[-0.2ex]{1.5em}{0.4pt}}",
})


def tex(s):
    """Plain figure text to LaTeX: escape specials, draw blanks as a rule."""
    s = s.replace("%", r"\%").replace("&", r"\&").replace("≈", r"$\approx$").replace("·", r"$\cdot$")
    return s.replace("___", r"\blank{}").replace("  ", r"\quad ")


def styled(s, bold=False, italic=False, sans=False):
    s = tex(s)
    # Text inside a coloured shape (tiles, bars, key): Latin Modern Sans. Semibold condensed for tile words and
    # group names, regular for the words listed in a bar. Text outside the shapes is in the report's serif.
    if sans and bold:
        return r"{\sffamily\fontseries{sbc}\selectfont " + s + "}"
    if sans:
        return r"{\sffamily " + s + "}"
    # puzzle words in labels: small capitals, as in the report's text
    s = re.sub(r"(?<![\\A-Za-z])([A-Z]{2,})(?![a-z])", lambda m: r"\textsc{" + m.group(1).lower() + "}", s)
    if bold:
        s = r"\textbf{" + s + "}"
    if italic:
        s = r"\textit{" + s + "}"
    if sans:
        s = r"\textsf{" + s + "}"
    return s
GROUP_COLS = ["#F2D46B", "#9CC47A", "#8DB4E0", "#B88BD0"]  # easiest -> hardest
INK, QUIET, ACCENT = "#222222", "#666666", "#C0392B"


def _png(name):
    """PNG preview from the PDF (matplotlib's own PNG output with LaTeX text needs dvipng, not installed)."""
    subprocess.run(["pdftoppm", "-r", "220", "-png", "-singlefile", str(OUT / f"{name}.pdf"), str(OUT / name)],
                   check=True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    _png(name)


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
# every board figure. Two kinds of row, and nothing else:
#   a guess       four separate tiles; label on the left says what happened, the game's answer is right-aligned
#                 in bold at the tiles' right edge (so answers form one column);
#   a real group  one coloured bar with the group's name centred on top and its words in the same four columns.
# Colour is always a word's real group (yellow easiest, purple hardest) and encodes nothing else.
TW, TH, TG = 0.66, 0.29, 0.05          # tile width, tile height, gap between tiles
PW = 4 * TW + 3 * TG                   # panel width
LAB = 0.20                             # label line above each row of tiles
ROW = LAB + TH + 0.09                  # row pitch
PGAP = 0.45                            # gap between side-by-side panels
FS_TILE, FS_LAB, FS_TITLE, FS_NOTE = 7.0, 8.5, 10.0, 8.5
FS_DEF = 8.5                           # taxonomy definitions
LAB_INK = "#333333"
STATUS_WORD = {"correct": "correct", "one_away": "one away", "wrong": "wrong"}


M = 0.06                               # margin around every figure
OVERFLOW = []


def canvas(w, h):
    fig = plt.figure(figsize=(w + 2 * M, h + 2 * M))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-M, w + M); ax.set_ylim(h + M, -M); ax.axis("off")
    return fig, ax


_W = {}


def text_w(s, size, bold=False, italic=False, sans=False):
    """Width in inches, measured by LaTeX itself on the same string the figure draws."""
    key = (s, size, bold, italic, sans)
    if key not in _W:
        _W[key] = TexManager.get_text_width_height_descent(styled(s, bold, italic, sans), size)[0] / 72
    return _W[key]


def check(s, size, maxw, bold=False, italic=False):
    if maxw and text_w(s, size, bold, italic) > maxw + 1e-6:
        OVERFLOW.append(f"{s!r} is {text_w(s, size, bold, italic):.2f} in, limit {maxw:.2f}")


def put(ax, x, y, s, size, color="#222222", bold=False, italic=False, sans=False, **kw):
    ax.text(x, y, styled(s, bold, italic, sans), fontsize=size, color=color, **kw)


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
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    _png(name)


def word_on_tile(word):
    """Every tile word is set at the same size; flag any word that would not fit."""
    if text_w(word, FS_TILE, bold=True, sans=True) > TW - 0.08:
        OVERFLOW.append(f"tile {word!r} too wide")
    return word


def levels(pid):
    return {w: gi for gi, (_, ws) in enumerate(PUZ[pid]) for w in ws}


def tile(ax, x, y, word, level):
    ax.add_patch(FancyBboxPatch((x, y), TW, TH, boxstyle="round,pad=0,rounding_size=0.035", fc=GROUP_COLS[level],
                                ec="none"))
    put(ax, x + TW / 2, y + TH / 2, word_on_tile(word), FS_TILE, INK, bold=True, sans=True, ha="center", va="center")


def left_right(ax, x, y, left, right=None, size=FS_LAB, color=LAB_INK):
    """Text on the left; an answer right-aligned in bold at the panel's right edge."""
    put(ax, x, y, left, size, color, va="center")
    used = text_w(left, size) + (text_w(right, size, bold=True) + 0.15 if right else 0)
    if used > PW + 1e-6:
        OVERFLOW.append(f"{left!r} + {right!r} is {used:.2f} in, limit {PW:.2f}")
    if right:
        put(ax, x + PW, y, right, size, INK, bold=True, ha="right", va="center")


def title(ax, x, y, text, result=None):
    """Panel title; a game result, if any, right-aligned like the answers below it."""
    put(ax, x, y, text, FS_TITLE, INK, bold=True, va="center")
    used = text_w(text, FS_TITLE, bold=True) + (text_w(result, FS_TITLE, bold=True) + 0.15 if result else 0)
    if used > PW + 1e-6:
        OVERFLOW.append(f"title {text!r} is too wide")
    if result:
        put(ax, x + PW, y, result, FS_TITLE, INK, bold=True, ha="right", va="center")


def guess_row(ax, x, y, left, answer, words, lv):
    """A guess: four separate tiles. y is the top of the label line."""
    left_right(ax, x, y + 0.08, left, answer)
    for j, w in enumerate(words):
        tile(ax, x + j * (TW + TG), y + LAB, w, lv[w])


def caps(name):
    """Group names inside boxes are in capitals, like the words; decades keep a lowercase s ('70s)."""
    return name.upper().replace("0S", "0s")


def in_box(s, maxw, bold):
    if text_w(s, FS_TILE, bold=bold, sans=True) > maxw:
        OVERFLOW.append(f"{s!r} too wide for its box")
    return s


def group_bar(ax, x, y, name, words, level):
    """A real group: one bar in its colour; the name (semibold) over its words (regular), same size, as one centred
    two-line block. The words sit in the four tile columns, so they line up with any guess drawn above."""
    ax.add_patch(FancyBboxPatch((x, y + 0.01), PW, LAB + TH - 0.01, boxstyle="round,pad=0,rounding_size=0.035",
                                fc=GROUP_COLS[level], ec="none"))
    put(ax, x + PW / 2, y + 0.175, in_box(caps(name), PW - 0.2, True), FS_TILE, INK, bold=True, sans=True,
        ha="center", va="center")
    for j, w in enumerate(words):
        half = text_w(w, FS_TILE, sans=True) / 2
        cx = min(max(x + j * (TW + TG) + TW / 2, x + 0.06 + half), x + PW - 0.06 - half)   # keep off the bar's edge
        put(ax, cx, y + 0.325, in_box(w, TW + TG - 0.06, False), FS_TILE, INK, sans=True, ha="center", va="center")


def guess_rows(ax, x, y, hist, lv, notes=None):
    for k, h in enumerate(hist):
        left = f"Guess {k + 1}" + ((notes or {}).get(k + 1, ""))
        guess_row(ax, x, y + k * ROW, left, STATUS_WORD[h["feedback"]], h["guess"], lv)


def colour_key(ax, x, y, W, names):
    """The colour key: the four real groups as bars with names only, across the full width."""
    g = 0.06; bw = (W - 3 * g) / 4
    for i, nm in enumerate(names):
        ax.add_patch(FancyBboxPatch((x + i * (bw + g), y), bw, 0.38, boxstyle="round,pad=0,rounding_size=0.035",
                                    fc=GROUP_COLS[i], ec="none"))
        lines, cur = [], ""
        if "|" in nm:                                   # line break chosen by hand
            lines, nm = [caps(s) for s in nm.split("|")[:-1]], nm.split("|")[-1]
        for word in caps(nm).split():
            nxt = f"{cur} {word}".strip()
            if cur and text_w(nxt, FS_TILE, bold=True, sans=True) > bw - 0.12:
                lines.append(cur); cur = word
            else:
                cur = nxt
        lines.append(cur)
        if len(lines) > 2:
            OVERFLOW.append(f"key name {nm!r} needs {len(lines)} lines")
        for k, l in enumerate(lines):
            put(ax, x + i * (bw + g) + bw / 2, y + 0.19 + (k - (len(lines) - 1) / 2) * 0.13, l, FS_TILE, INK,
                bold=True, sans=True, ha="center", va="center")


def fig_board_spin():
    pid = "2024-05-10"; lv = levels(pid)
    names = ["Chutzpah", "Accessories for|dog walking", "Things that spin", "Lead singers of|’70s rock bands"]
    W = 2 * PW + PGAP
    n = max(len(game(pid, "P1_greedy")), len(game(pid, "P2_map")))
    H = 0.64 + 0.17 + n * ROW
    fig, ax = canvas(W, H)
    colour_key(ax, 0, 0, W, names)
    for c, (pol, head, res, notes) in enumerate((
            ("P1_greedy", "Greedy player", "lost", {2: ", ruled out by guess 1"}),
            ("P2_map", "Best-guess player", "won", {5: ", PLANT swapped for TOP"}))):
        x = c * (PW + PGAP)
        title(ax, x, 0.64, head, res)
        guess_rows(ax, x, 0.81, game(pid, pol), lv, notes)
    save_exact(fig, "fig_board_spin")


def fig_board_shoe():
    pid = "2024-04-06"; lv = levels(pid)
    names = ["Intrinsic motivators", "Summer gear", "Collection", "Horse___"]
    W, H = 2 * PW + PGAP, 0.27 + 4 * ROW
    fig, ax = canvas(W, H)
    title(ax, 0, 0.1, "The real groups")
    for gi, (nm, (_, ws)) in enumerate(zip(names, PUZ[pid])):
        group_bar(ax, 0, 0.27 + gi * ROW, nm, sorted(ws), gi)
    x = PW + PGAP
    title(ax, x, 0.1, "Best-guess player", "lost")
    guess_rows(ax, x, 0.27, game(pid, "P2_map"), lv,
               {2: ", HAT left out", 3: ", SHORTS left out", 4: ", TEE left out"})
    save_exact(fig, "fig_board_shoe")


def fig_taxonomy():
    panels = [
        ("1  Double meaning", "2024-02-01",
         "One word, two senses: its everyday sense fits one group, and the puzzle uses the other.",
         ("Guessed", ["CLIP", "CUT", "TRIM", "PRUNE"], "one_away"),
         [("Make shorter", ["CLIP", "CUT", "TRIM", "PARE"]), ("Wrinkly things", ["BRAIN", "PUG", "WALNUT", "PRUNE"])],
         ("PRUNE kept in 3 guesses", "lost")),
        ("2  Wordplay in disguise", "2024-01-25",
         "Its real group uses the word’s letters or sound, while its meaning points to another group.",
         ("Guessed", ["GLYPH", "ICON", "SYMBOL", "LEGEND"], "one_away"),
         [("Pictograph", ["GLYPH", "ICON", "SYMBOL", "CHARACTER"]),
          ("Words beginning with body parts", ["HANDSOME", "HIPPO", "LIPID", "LEGEND"])],
         ("LEGEND kept in 2 guesses", "lost")),
        ("3  Phantom group", "2025-01-31",
         "Four words that look like a group but come from two different real groups.",
         ("Guessed, rated 68% likely", ["BACK", "BREAST", "CHEST", "TRUNK"], "wrong"),
         [("Starts of swimming strokes", ["BACK", "BREAST", "BUTTER", "FREE"]),
          ("Storage containers", ["CASE", "CRATE", "CHEST", "TRUNK"])],
         ("Recovered from this mistake", "won")),
        ("4  Weak link", "2024-09-09",
         "A real group whose last member fits only in an unusual sense, so another word looks better.",
         ("Guessed", ["PLATTER", "SAMPLER", "TASTING", "COMMUNITY"], "one_away"),
         [("Flavor assortment", ["PLATTER", "SAMPLER", "TASTING", "FLIGHT"]),
          ("Sitcoms", ["BLOSSOM", "COACH", "FULL HOUSE", "COMMUNITY"])],
         ("FLIGHT never tried", "lost")),
    ]
    PH = 0.62 + 3 * ROW + 0.16
    W, H = 2 * PW + PGAP, 2 * PH + 0.3
    fig, ax = canvas(W, H)
    for i, (head, pid, defn, (glab, gw, gst), real, (foot, res)) in enumerate(panels):
        lv = levels(pid)
        x, y = (i % 2) * (PW + PGAP), (i // 2) * (PH + 0.3)
        title(ax, x, y + 0.1, head)
        lines = wrap(defn, FS_DEF, PW)
        if len(lines) > 2:
            OVERFLOW.append(f"definition longer than two lines: {defn!r}")
        for k, line in enumerate(lines):
            put(ax, x, y + 0.29 + k * 0.155, line, FS_DEF, INK, va="center")
        guess_row(ax, x, y + 0.58, glab, STATUS_WORD[gst], gw, lv)
        for k, (nm, ws) in enumerate(real):
            group_bar(ax, x, y + 0.58 + (k + 1) * ROW, nm, ws, lv[ws[0]])
        left_right(ax, x, y + 0.58 + 3 * ROW + 0.06, foot, res)
    save_exact(fig, "fig_taxonomy")


def fig_control_boys():
    real = [("Verbs in a cake recipe", ["BAKE", "BEAT", "FROST", "PREHEAT"]),
            ("What a heart does when excited", ["POUND", "PUMP", "RACE", "THROB"]),
            ("Ecclesiastical titles", ["BISHOP", "PASTOR", "POPE", "PRIOR"]),
            ("___ Boys", ["BAD", "BEACH", "HARDY", "PET SHOP"])]
    ctrl = [("Granola ingredients", ["HONEY", "NUTS", "OATS", "SEEDS"]),
            ("Be adjacent to", ["ABUT", "FLANK", "NEIGHBOR", "TOUCH"]),
            ("N.F.L. team member", ["COWBOY", "JET", "RAM", "RAVEN"]),
            ("___ Boys", ["BAD", "BEACH", "HARDY", "PET SHOP"])]
    W, H = 2 * PW + PGAP, 0.27 + 4 * ROW + 0.2
    fig, ax = canvas(W, H)
    for c, (head, rows, n) in enumerate((("Real board", real, 0), ("Control board (groups swapped)", ctrl, 1))):
        x = c * (PW + PGAP)
        title(ax, x, 0.1, head)
        for gi, (nm, ws) in enumerate(rows):
            group_bar(ax, x, 0.27 + gi * ROW, nm, ws, gi)
        left_right(ax, x, 0.27 + 4 * ROW + 0.06, "___ Boys suggested", f"{n} of 6 attempts")
    save_exact(fig, "fig_control_boys")


def fig_aha():
    pid = "2024-04-06"; lv = levels(pid)
    before = [("Intrinsic motivators", ["DESIRE", "DRIVE", "RESOLVE", "WILL"], "fits"),
              ("Summer gear", ["SHORTS", "SUNGLASSES", "TEE", "SHOE"], "fits loosely"),
              ("Collection", ["ARRAY", "BATTERY", "SERIES", "SET"], "fits"),
              ("Left over", ["FLY", "POWER", "RADISH", "HAT"], "no shared label")]
    after = [("Intrinsic motivators", ["DESIRE", "DRIVE", "RESOLVE", "WILL"]),
             ("Summer gear", ["HAT", "SHORTS", "SUNGLASSES", "TEE"]),
             ("Collection", ["ARRAY", "BATTERY", "SERIES", "SET"]),
             ("Horse___", ["FLY", "POWER", "RADISH", "SHOE"])]
    gap = 0.7
    W, H = 2 * PW + gap, 0.27 + 4 * ROW
    fig, ax = canvas(W, H)
    title(ax, 0, 0.1, "Best explanation without Horse___")
    for gi, (nm, ws, verdict) in enumerate(before):
        guess_row(ax, 0, 0.27 + gi * ROW, nm, verdict, ws, lv)
    x = PW + gap
    title(ax, x, 0.1, "After adding one label")
    for gi, (nm, ws) in enumerate(after):
        group_bar(ax, x, 0.27 + gi * ROW, nm, ws, gi)
    ym = 0.27 + 1.5 * ROW + LAB
    ax.add_patch(FancyArrowPatch((PW + 0.12, ym + 0.12), (PW + gap - 0.12, ym + 0.12), arrowstyle="-|>",
                                 mutation_scale=16, lw=1.8, color=INK))
    put(ax, PW + gap / 2, ym - 0.08, "Aha!", 11, INK, bold=True, ha="center", va="center")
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
        ("Play", "exact inference", "#37474F", ["Rules out every split", "that contradicts", "an answer"], "Picks the next guess"),
        ("Game", "the puzzle", "#8A6A3F", ["Answers each guess:", "correct, one away", "or wrong"], "Four mistakes max"),
    ]
    top, hh, bh = 0.0, 0.32, 2.12
    for x, (name, kind, col, lines, out) in zip(xs, stages):
        ax.add_patch(FancyBboxPatch((x, top), w, bh, boxstyle="round,pad=0,rounding_size=0.06", fc="white",
                                    ec="#C3C8CF", lw=1.0))
        ax.add_patch(FancyBboxPatch((x, top), w, hh, boxstyle="round,pad=0,rounding_size=0.06", fc=col, ec="none"))
        ax.add_patch(Rectangle((x, top + hh - 0.08), w, 0.08, fc=col, ec="none"))
        check(name, 10, w - 0.2, bold=True)
        put(ax, x + w / 2, top + hh / 2, name, 10, "white", bold=True, va="center", ha="center")
        put(ax, x + w / 2, top + hh + 0.15, kind, 8.5, LAB_INK, italic=True, va="center", ha="center")
        for k, l in enumerate(lines):
            check(l, 8.5, w - 0.14)
            put(ax, x + w / 2, top + 1.36 + k * 0.16, l, 8.5, INK, ha="center", va="center")
        check(out, 8.5, w - 0.1, bold=True)
        put(ax, x + w / 2, top + 1.93, out, 8.5, INK, bold=True, ha="center", va="center")
    cy = top + 0.93                                            # centre of the illustration band
    x0 = xs[0] + (w - (4 * 0.15 + 3 * 0.03)) / 2
    for r, cols in enumerate(([1, 1, 1, 3], [2, 2, 2, 2], [0, 3, 0, 0])):
        for j, ci in enumerate(cols):
            ax.add_patch(FancyBboxPatch((x0 + j * 0.18, cy - 0.26 + r * 0.19), 0.15, 0.14,
                                        boxstyle="round,pad=0,rounding_size=0.02", fc=GROUP_COLS[ci], ec="none"))
    for r, v in enumerate((0.86, 0.41, 0.12)):
        y = cy - 0.19 + r * 0.19
        ax.add_patch(Rectangle((xs[1] + 0.2, y - 0.055), 0.7 * v, 0.11, fc="#B8C3E3", ec="none"))
        put(ax, xs[1] + 0.2 + 0.7 * v + 0.05, y, f"{v:.2f}", 8, INK, va="center")
    put(ax, xs[2] + w / 2, cy - 0.07, "2,627,625", 13, "#37474F", bold=True, ha="center", va="center")
    put(ax, xs[2] + w / 2, cy + 0.17, "possible solutions", 8.5, INK, ha="center", va="center")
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
    put(ax, (xa + xb) / 2, cy - 0.25, "guess", 8.5, INK, ha="center", va="center")
    put(ax, (xa + xb) / 2, cy + 0.33, "answer", 8.5, INK, ha="center", va="center")
    save_exact(fig, "fig_pipeline")


# ---------- ladder ----------
def fig_ladder():
    # Sources: results/round1/summary_test+extra.json (model alone 6.0, greedy 11.1, best-guess 20.6);
    # results/01_model_vs_system/mix_eval.json "two models + wordplay + checker" (best combination 34.6 / 36.3).
    rows = [("Model alone", 6.0), ("System, greedy player", 11.1), ("System, best-guess player", 20.6),
            ("Best combination, best-guess", 34.6), ("Best combination, look-ahead", 36.3)]
    fig, ax = plt.subplots(figsize=(5.6, 2.2))
    ys = range(len(rows))[::-1]
    cols = ["#B0B0B0", "#8DB4E0", "#4A7FC1", "#2E5C99", "#1F3F6E"]
    ax.barh(list(ys), [v for _, v in rows], color=cols, height=0.62)
    for y, (lab, v) in zip(ys, rows):
        ax.text(v + 0.6, y, f"{v:.1f}\\%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(ys)); ax.set_yticklabels([r for r, _ in rows])
    ax.set_xlim(0, 42); ax.set_xlabel(tex("Wins on the 350 held-out puzzles (%)"))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig_ladder")


# ---------- example boards ----------
def fig_control():
    r = json.loads((REPO / "results/04_control_boards/result.json").read_text())
    real, mix = r["real dev"], r["mixed"]
    metrics = [(tex("Wins, best-guess (%)"), 100 * real["win"]["P2_map"], 100 * mix["win"]["P2_map"]),
               (tex("Purple groups suggested (%)"), 100 * real["recall_by_colour"][3], 100 * mix["recall_by_colour"][3])]
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    w = 0.36
    for i, (lab, a, b) in enumerate(metrics):
        ax.bar(i - w / 2, a, w, color="#9AA5B1", edgecolor="white", linewidth=1.5, label="Real puzzles" if i == 0 else None)
        ax.bar(i + w / 2, b, w, color="#2E5C99", edgecolor="white", linewidth=1.5, label="Control boards, same groups" if i == 0 else None)
        ax.text(i - w / 2, a + 1, f"{a:.0f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, b + 1, f"{b:.0f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels([m[0] for m in metrics])
    ax.set_ylim(0, 52); ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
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
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
    print("text too wide:", OVERFLOW or "none")
