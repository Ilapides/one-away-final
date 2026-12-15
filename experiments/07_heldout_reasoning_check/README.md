# 07 Held-out test of the reasoning check (report 5.8)

**Question.** Does candidate C, the only one that qualified on development puzzles, improve the best-guess player
on the 350 held-out puzzles?

**Plan, frozen before the run.** `results/07_heldout_reasoning_check/PLAN_C_heldout.md`; its SHA-256 is the
first line of `heldout_C.log` in the same folder. Same baseline, scorer refit and players as
`06_candidate_improvements`, with C at 2 checks per puzzle. Primary comparison: best-guess wins, C minus
baseline, with a paired bootstrap 95% interval over the 350 puzzles. C counts as a confirmed gain only if the
lower end of that interval is above zero.

| Command | What it does | Output (`results/07_heldout_reasoning_check/`) |
|---|---|---|
| `python heldout_C.py gpu` | Qwen3 14B reasoning check on each puzzle's top contested pair (700 checks, about 1 h 50 min) | `C_heldout.jsonl` |
| `python heldout_C.py play` | Refit the scorer with and without C's features, play both players, compare | `C_heldout.json`, `C_heldout_games.json` |

**Result.** No confirmed gain. Best-guess 32.3% → 31.1%, −1.1 points [−3.4, +1.1]; look-ahead 34.3% → 33.7%,
−0.6 [−2.9, +1.7]. 699 of 700 checks returned an answer. The baseline replayed here matches
`results/01_model_vs_system/mix_eval.json` exactly.
