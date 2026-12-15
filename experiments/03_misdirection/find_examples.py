"""Pull concrete decoy examples from committed round-1 dev games (best-guess player, P2_map).

For each "one away" guess: the guess, the real group it was closest to (3 shared words), the odd word
out and the group that word really belongs to. Also lists purple groups. Output: examples.json.
"""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json
from pathlib import Path

REPO = _P.REPO
puz = {}
for line in (REPO / "data/connections-data/data/all_puzzles.jsonl").read_text().splitlines():
    d = json.loads(line)
    puz[d["date"]] = [(c["title"], [x["content"] for x in c["cards"]], i) for i, c in enumerate(d["categories"])]

out = []
for f in sorted((REPO / "results/round1/dev/P2_map").glob("*.json")):
    g = json.loads(f.read_text())
    groups = puz[g["pid"]]
    for h in g["history"]:
        if h["feedback"] != "one_away":
            continue
        guess = set(h["guess"])
        real = max(groups, key=lambda t: len(guess & set(t[1])))
        odd = (guess - set(real[1])).pop()
        home = next(t for t in groups if odd in t[1])
        out.append({"pid": g["pid"], "won": g["won"], "guess": sorted(guess),
                    "real_group": real[0], "real_words": real[1], "missing": (set(real[1]) - guess).pop(),
                    "decoy_word": odd, "decoy_belongs_to": home[0],
                    "board": {t[0]: t[1] for t in groups}})
_P.results_dir(__file__).joinpath("examples.json").write_text(json.dumps(out, indent=1))
print(len(out), "one-away guesses")
for e in out[:40]:
    print(f"{e['pid']}: guessed {e['guess']} | real '{e['real_group']}' needs {e['missing']}, "
          f"{e['decoy_word']} is really '{e['decoy_belongs_to']}'")
