# Research log

What we ran, in order, what each result was and what we decided after it. Dates are when the result was
produced. Win rates are for the best-guess player unless stated; ranges in brackets are 95% paired bootstrap
intervals. "Development" is the 100 development puzzles; "held-out" is the 350 test + extra puzzles.

## October 2026: base system, frozen split and decision rule

**Question.** Does exact reasoning about the game's feedback help a small language model play Connections?

**Setup, fixed before any test evaluation.**
- Puzzle split drawn once with seed 0 (`splits/splits.json`): training 300, development 100, test 200, extra
  150 (reserved), unused 248, and 60 puzzles from 2023 for a memorisation check.
- Decision rule written down in advance: belief tracking must beat greedy play by at least 5 points with an
  interval above zero, the system must beat the model alone with an interval above zero, and greedy play must
  win between 10% and 85%. If an interval straddled a threshold, the reserved 150 would be evaluated too.

**Changes made on training puzzles only.**
- Suggestion prompt revised once (model-only recall 18.8% to 26.6% on 16 training puzzles).
- Suggester variants compared on 30 training puzzles; we fixed two prompt styles × 3 attempts plus the 100
  most similar word sets (recall 50.8%).
- The scorer was fit on 120 of the 300 training puzzles to save generation time. The learning curve was flat
  (AUC 0.810 at 30 puzzles, 0.823 at 120), so the remaining 180 were never generated.
- Look-ahead depth 2 was chosen for running time; its training win rate matched depth 1.

**Development result.** Model alone 8%, greedy 11%, best-guess 21%, look-ahead 18%; with every real group
added to the candidates, best-guess reached 44%. No setting was changed after these numbers.

**Decision.** Run the locked test evaluation.

## 29 October 2026: round 1 on held-out puzzles

**Result.** On the 200 test puzzles, look-ahead beat greedy by +11.5 [7.5, 16.0] and the model alone by +17.0
[11.5, 23.0]. Greedy won 12.0% [7.5, 16.5], an interval straddling the 10% floor, so the rule required the
reserved 150 as well (greedy 10.0%). Pooled over 350: model alone 6.0%, greedy 11.1%, best-guess 20.6%,
look-ahead 21.1%; best-guess beat greedy by +9.4 [6.6, 12.6]. Verdict under the rule: go, marginal on the
greedy floor.

**Diagnostics.** Only 53% of real groups (21% of purple groups) were ever suggested. Even with every real
group available, best-guess lost about 60% of the test games. Look-ahead gained 1 point over best-guess at nine
times the cost.

**Decision.** Spend effort on suggesting and ranking, not on deeper search. From here on, ideas were developed
on the development puzzles only; the 350 were used to check results found there, and a final test would be
drawn from the 248 unused puzzles.

## 5–6 December 2026: replication with fresh model outputs

**Question.** Do the round-1 results depend on one particular draw of model outputs?

**Method.** We reran the base system from a clean checkout with new model responses (same prompts and seeds;
the model's outputs differ between runs).

**Result.** Held-out: model alone 3.7%, greedy 10.6%, best-guess 23.4%; best-guess beat greedy by +12.9
[9.4, 16.3]. (`results/01_model_vs_system/replication/`)

**Decision.** The belief-tracking gain holds. The original run stays the main result; this is the replication.

## 6 December 2026: where the system fails (development puzzles)

**Question.** Is the limit that real groups are never suggested, or that they are ranked below wrong ones?

**Method.** Two oracle tests, each replacing one part with a perfect one: add every missing real group to the
candidates, or give every suggested real group the top score. We also counted how often a wrong group sharing
three words with a real group scores higher than it. (`experiments/02_two_hurdles/`)

**Result.** Perfect suggesting: 21% to 44% (+23). Perfect ranking: 21% to 57% (+36). 35% of real groups (62%
of purple) are never suggested, even with 18 attempts plus the similarity search. When a real group is
suggested, a decoy outscores it 60% of the time.

**Decision.** Both hurdles are large; work on both. Try more and different suggesters, code for wordplay, a
model that checks candidate groups, and a stronger scorer.

## 6 December 2026: dimensions of the problem (development puzzles)

| What we varied | Result | Decision |
|---|---|---|
| Model size as suggester (3B, 8B, 14B) | Recall 29%, 40.5%, 38% | Size does not buy better suggestions |
| Attempts (6, 12, 18, 36) | Recall 53.5% to 73%; wins 21%, 23%, 25%, 26% | Use 36 attempts |
| Second model at equal attempts | +10 [+2, +18] | Carry forward; check on held-out |
| Wordplay in code | Covers 11% of purple groups; found 9 groups the model never suggested in 36 attempts | Carry forward |
| Wordplay-only prompt | Found 2 of 100 purple groups | Drop |
| Model as checker (8B, 14B, Qwen3 14B reasoning) | 8B rates about 95% of real and wrong groups as fitting; 14B 67% vs 20%; reasoning model 86% vs 37%, about two minutes per answer | Carry forward the 14B checker; the reasoning model only for a few close calls |
| Scorer (logistic regression vs gradient-boosted trees) | Trees rank slightly better (AUC 0.84 vs 0.82) but win fewer games (18% vs 21%) | Keep logistic regression |
| Similarity model (Qwen3-Embedding 0.6B vs nomic-embed-text) | 18% vs 21% (−3 [−10, +3]) | Keep nomic-embed-text |
| Re-asking on the remaining words | With 8 words left, 86% of real groups suggested, against 40.5% on the full board | Test in play on held-out |

## 6 December 2026: control boards (development puzzles)

**Question.** How much do the editor's deliberate decoys cost?

**Method.** 100 boards, each built from four groups taken from four different development puzzles, so no word
was placed to mislead; same pipeline. (`experiments/04_control_boards/`)

**Result.** Wins 21% to 37%; groups solved per game 1.55 to 2.18; purple groups suggested 22% to 37%.
22 purple groups were suggested on a control board but never on their real board.

**Decision.** Report the decoys as a measured cost of about 16 points.

## 7 December 2026: checking the development gains on held-out puzzles

**Result.** Best combination (two models, wordplay code, 14B checker): best-guess 34.6%, look-ahead 36.3%.
- Second model at equal attempts: +2.0 [−2.3, +6.3]. The development gain came from more attempts, not from a
  second model.
- 14B checker: +0.3 for best-guess (+5 on development); +3.7 [+1.1, +6.6] for look-ahead.
- Re-asking on remaining words: +4.6 [+0.6, +8.6] for look-ahead on the base system; no clear gain on top of
  the best combination.

**Deviation.** After a first look at these results we widened the set of candidates the checker sees on the
training puzzles. The 350 are therefore not fully clean for the checker.

**Decision.** Screen any further idea on development puzzles only, under an inclusion rule fixed before the
runs, and take only qualifying ideas to the held-out puzzles.

## 7 December 2026: screen of five candidate improvements (development puzzles)

**Rule, fixed before the runs.** A candidate qualifies if its best-guess win rate is at least the baseline's
(two models plus wordplay code, no checker: 33%). Candidate D would run only if a CPU check found at least 3 new
real groups. The reasoning check was capped at 2 calls per puzzle for GPU time before any result was seen.

| Candidate | Best-guess change | Look-ahead change | Qualifies |
|---|---|---|---|
| A. Swap groups after "one away" | +1 [−2, +5] | −3 [−7, +1] | Only just |
| B. Flag groups where a fifth word also fits | −1 [−6, +4] | +3 [−1, +8] | No |
| C. Reasoning check on the top contested pair | +3 [0, +7] | +1 [−2, +5] | Yes |
| D. Letter operations in code | Not run: the CPU check found 1 new real group | | No |
| E. Assume one group, split the other 12 words | −3 [−7, 0] | −1 [−5, +2] | No |

(`results/06_candidate_improvements/`)

**Decision.** Test C on the held-out puzzles with the analysis fixed in advance. Its interval touches zero, so
on development puzzles it is a candidate, not evidence of a gain.

## 8–15 December 2026: what the decoys look like

The project was presented on 8 December. The main feedback was to show concrete examples of decoys.

**Method.** We went through the best-guess player's development games (`experiments/03_misdirection/`). We
listed every "one away" guess, the purple groups suggested on control boards but not on their real boards, and
the groups only code found.

**Result.** Of 350 wrong guesses, 186 were one away, 77 took two words from each of two groups, 82 took two
from one group and one each from two others, and 5 took one word from each group. In one-away guesses the
out-of-place word came from the purple group 79 times out of 186 (42%; an even spread would give 25%). From
these we describe four kinds of misdirection: double meaning, wordplay in disguise, phantom group and weak
link (report section 5.4).

## 15 December 2026: held-out test of the reasoning check

**Method.** We wrote down and froze the analysis plan before any model call on the held-out puzzles
(`experiments/07_heldout_reasoning_check/`): same baseline and settings as the development screen, best-guess
wins as the primary measure, and a confirmed gain only if the lower end of the 95% interval is above zero.

**Result.** No confirmed gain: best-guess −1.1 points [−3.4, +1.1], look-ahead −0.6 [−2.9, +1.7] on the 350
held-out puzzles. The baseline replayed for this test matched the earlier held-out result exactly.

**Decision.** C is not added to the system. It is the third development gain that did not hold up on held-out
puzzles, after the second model and the 14B checker for the best-guess player.

## Next steps

- **Final test on 150 untouched puzzles** drawn from the unused 248: analysis plan drafted 7 December, not
  frozen; not run.
- **Comparison with large API models,** promised in the proposal: not done.
- **Abduction prompted by surprise** (report section 6.2): score complete explanations of the board (four
  category labels plus a partition) by how well the labels explain their words. When the best explanation
  leaves words poorly explained, or a "one away" shows a word is misplaced, ask for a new label for just those
  words, and keep it if the best explanation improves sharply. Proposed, not built.
