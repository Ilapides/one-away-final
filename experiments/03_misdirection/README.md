# 03 Kinds of misdirection (report 5.4)

**Question.** What do the decoys look like, and how often does each shape occur?

| Script | What it does | Output (`results/03_misdirection/`) |
|---|---|---|
| `find_examples.py` | Every "one away" guess in the best-guess player's development games, with the word's real group | `examples.json` |
| `more_examples.py` | Purple groups suggested on control boards but not on their real boards; groups only code found; one-away repairs | `more_examples.json` |
| `taxonomy_counts.py` | Shapes of all wrong guesses, where the out-of-place word comes from, and whether each real group on the example boards was among the candidates | `taxonomy_counts.json` |

No model calls.

**Result.** 350 wrong guesses: 186 one away, 77 two-and-two, 82 two-one-one, 5 one from each group. The
out-of-place word in a one-away guess came from the purple group 79 times out of 186. Four kinds: double
meaning, wordplay in disguise, phantom group, weak link.
