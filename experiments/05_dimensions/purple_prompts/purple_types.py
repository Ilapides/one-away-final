"""Classify train-split purple category titles into wordplay types (title regexes; train only)."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import json, re, sys
from collections import Counter
from pathlib import Path
def _load():
    return [l.strip() for l in _P.results_dir(__file__).joinpath("train_purple_titles.txt").read_text().splitlines() if l.strip()]


RULES = [
 ("fill-in compound (___ X, X ___, words before/after)", r"___|WORDS? (AFTER|BEFORE)|PRECEDE|FOLLOW|PREFIX|SUFFIX|^[A-Z.-]+ ___|___ ?[A-Z]+$"),
 ("homophone / sounds like", r"HOMOPHONE|SOUND(S)? LIKE|RHYME"),
 ("letter edit (plus/minus/changed letter, anagram)", r"\bPLUS\b|MINUS|LETTER|CHANGED|REPLACED|ANAGRAM|SILENT|REVERSED|BACKWARD|SPELLED"),
 ("hidden / starts / ends with a word", r"START|BEGIN|ENDING|ENDS? WITH|HIDDEN|WORDS WITH|CONTAIN|INSIDE"),
 ("polysemy (what X might mean, things with/called)", r"MIGHT (MEAN|REFER|INDICATE|REPRESENT)|THINGS (WITH|CALLED|YOU CAN|THAT)|SO TO SPEAK|LITERAL"),
]
def classify(t):
    return next((n for n, r in RULES if re.search(r, t)), "knowledge / trivia / other")


def main():
    T = _load()
    cnt, ex = Counter(), {}
    for t in T:
        k = classify(t)
        cnt[k] += 1; ex.setdefault(k, []).append(t)
    for k, v in cnt.most_common():
        print(f"{v:4d} {v/len(T):5.1%}  {k}   e.g. {' | '.join(ex[k][:4])}")
    _P.results_dir(__file__).joinpath("purple_types.json").write_text(json.dumps({"n": len(T), "counts": cnt, "examples": {k: v[:12] for k, v in ex.items()}}, indent=1))
    if "-v" in sys.argv: print("\n".join(ex["knowledge / trivia / other"]))


if __name__ == "__main__":
    main()
