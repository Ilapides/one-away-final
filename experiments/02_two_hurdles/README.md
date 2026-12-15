# 02 Two hurdles (report 5.3)

**Question.** Are real groups lost because they are never suggested, or because a decoy outscores them?

| Script | What it does | Output (`results/02_two_hurdles/`) |
|---|---|---|
| `scorer_ceiling.py` | Gives every suggested real group the board's top score (perfect ranking) and replays the games | `scorer_ceiling.json` |
| `second_suggester.py` | Recall and wins for 6 to 36 attempts, one or two models | `second_suggester.json` |
| `stack_eval.py dev` | Scorer variants on development puzzles; counts how often a decoy sharing three words outscores a real group | `stack_eval_*.json` |

The perfect-suggesting oracle is part of the base system's round 1 (`results/round1/dev/P2_oracle/`).

**Result.** Perfect suggesting 21% to 44%; perfect ranking 21% to 57%. 35% of real groups (62% of purple) are
never suggested; a decoy outscores a suggested real group 60% of the time. All on development puzzles.
