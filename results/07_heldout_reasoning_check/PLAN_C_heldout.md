# Held-out test of candidate C (reasoning check on close calls): analysis plan

Written and frozen on 15 December 2026, before any model call on the held-out puzzles for this test.
The SHA-256 of this file is recorded in `heldout_C.log` before the run starts.

## Question
Does candidate C, which raised best-guess wins by +3 points [0, +7] on the 100 development puzzles, raise wins
on the 350 held-out puzzles (test 200 + extra 150)?

## Conditions (identical to the development screen)
- **Baseline:** Llama 3.1 8B 9 attempts + Qwen 2.5 14B 9 attempts + code wordplay candidates. Scorer: logistic
  regression refit on the 120 train-fit puzzles. On the held-out set this is the "two models + wordplay" setting
  of `analysis/mix_eval.py`.
- **C:** the baseline plus three features from Qwen3 14B (thinking on, temperature 0.6, seed 0, same prompt as
  the development screen): checked, "no link" answered, and the number of other board words the model says also
  fit (capped at 6). The model checks both groups of the highest-scoring contested pair per puzzle (two
  candidates among the baseline scorer's top 10 that share exactly three words), at most 2 checks per puzzle.
  The scorer is refit on the 120 train-fit puzzles with the train-fit answers from the development screen,
  unchanged.
- **Players:** best-guess (BeliefMAP) and look-ahead (k = 12, depth 2), as in every other result.
- The 150 final-test puzzles and the unused 248 are not touched.

## Measures and decision rule
- **Primary:** best-guess win rate, C minus baseline, with a paired bootstrap 95% range over the 350 puzzles
  (`src.evaluate.paired_diff`, its fixed resampling).
- **Secondary:** the same for look-ahead; groups solved per game; how many checks returned an answer.
- **Decision:** C counts as a confirmed gain only if the lower end of the primary range is above zero. Otherwise
  we report "no confirmed gain". Both outcomes are reported with the numbers.
- A check that errors or times out is treated as not checked (all three features 0), and the count is reported.
  The analysis is not rerun with changed settings after the results are seen.
- Sanity check before reading the result: the baseline replayed by this script must reproduce `mix_eval.json`
  ("two models + wordplay": best-guess 32.3%, look-ahead 34.3%). If it does not, the cause is reported.
