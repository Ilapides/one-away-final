# One Away

**Where the difficulty lies in NYT Connections, and which kind of AI handles each part.**
Isaac Lapides and Riya Ahmed. CSCI 49394, Foundations and Practice of Modern AI Systems (Prof. Anita Raja), Hunter
College, Fall 2026.

Connections shows 16 words that form four hidden groups of four; a player may make four mistakes. We split the
job of solving it into three parts, so that each part can be measured on its own:

1. **Suggest** (statistical): a small language model (Llama 3.1 8B) is asked for candidate groups several
   times, alongside a word-similarity search (nomic-embed-text), code that finds wordplay, and optionally a
   second model (Qwen 2.5 14B). About 145 candidate groups per puzzle.
2. **Score** (learned): a calibrated logistic regression gives each candidate the probability that it is a
   real group.
3. **Play** (exact inference): a belief tracker over all 2,627,625 ways to split 16 words into four groups.
   Each answer from the game (correct, one away, wrong) rules out every split it contradicts. Three players
   choose guesses from these beliefs: greedy, best-guess and look-ahead.

## What this repository is

This repository is a summary of the finished work, not a record of how the work was done. It holds the final
code, the scripts and saved outputs behind each result in the report, and the report itself. The project was
developed in a separate working repository over the semester, with many branches, exploratory runs, abandoned
approaches and working notes; those are not included here. The commit history of this repository starts from
that finished state, so it does not show when or in what order the work was done. `RESEARCH_LOG.md` is a
condensed account of the main experiments and decisions in the order they happened, written from the working
records; it is not a complete day-by-day log.

## Results

Wins on the 350 held-out puzzles, with 95% bootstrap intervals in the report. One later change to the checker
was influenced by results on these puzzles (report section 8.1), so the top two rows may be slightly optimistic.

| Setting | Wins |
|---|---|
| The 8B model playing alone | 6.0% |
| System, greedy player | 11.1% |
| System, best-guess player | 20.6% |
| Best combination (two models, wordplay code, checker), best-guess player | 34.6% |
| Best combination, look-ahead player | 36.3% |

Belief tracking against greedy play over the same candidates: +9.4 points [6.6, 12.6]; a rerun with fresh
model outputs gave +12.9 [9.4, 16.3]. On the 100 development puzzles, two hurdles account for most losses:
35% of real groups (62% of purple groups) are never suggested, and when a real group is suggested, a wrong
group sharing three of its words outscores it 60% of the time. Boards rebuilt without the editor's deliberate
decoys raise best-guess wins from 21% to 37%.

`RESEARCH_LOG.md` records what we ran, in order, what each result was and what we decided after it.
The report (`report/report.pdf`) gives the full account.

**Status.** Final: everything in the table above and in report sections 5.1 to 5.8. The candidate
improvement we selected on development puzzles (a reasoning-model check) gave no confirmed gain on the
held-out puzzles (section 5.8, `experiments/07_heldout_reasoning_check/`). Not run: a final test on 150
untouched puzzles.

## Layout

| Path | What it is |
|---|---|
| `run_pilot.py`, `src/` | The base system: data, suggesters, scorer, belief tracker, players, game, evaluation. "Pilot" in names refers to this base system |
| `tests/` | Unit tests for the belief tracker and feedback rules (`python -m pytest tests -q`) |
| `splits/splits.json` | The puzzle split, drawn once with seed 0 and never changed |
| `experiments/NN_study/` | Scripts for each study after the base system, in report order; each folder has a README |
| `experiments/shared/` | Helpers used by several studies (candidate building, sampling, path handling) |
| `results/round1/`, `results/p0_llama3.1_8b/` | Base-system games and summaries: round 1, and the model playing alone |
| `results/NN_study/` | Outputs of each study, in folders matching `experiments/` |
| `results/model_outputs/samples/` | Parsed model suggestions per model, puzzle set and attempt range |
| `report/` | Report source, figures, the figure script and the PDF |

Puzzle sets (`splits/splits.json`): training 300 (120 used to fit the scorer), development 100, held-out 350
(the "test" 200 and "extra" 150 of the split file), unused 248 (the final test is drawn from these), and 60
puzzles from 2023 used only to check for memorization.

| Study | Report section |
|---|---|
| `01_model_vs_system` | 5.2 model alone vs system; the best combination; the replication |
| `02_two_hurdles` | 5.3 never suggested vs outscored by a decoy |
| `03_misdirection` | 5.4 four kinds of misdirection, worked examples |
| `04_control_boards` | 5.5 control boards without deliberate decoys |
| `05_dimensions` | 5.6 model size, attempts, prompts, wordplay code, checker, re-asking, similarity model, scorer |
| `06_candidate_improvements` | 5.7 screen of five candidate improvements on development puzzles |
| `07_heldout_reasoning_check` | 5.8 held-out test of the candidate we selected |

## Reproduce

```bash
python3.10 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -m pytest tests -q
python run_pilot.py precompute          # all 2,627,625 partitions, about 50 s
```

Analyses read saved model outputs (`results/model_outputs/`, and `out/` folders under `results/`) and need no
GPU. Base-system runs also read cached model responses and word embeddings in `cache/` (128 MB, provided
separately). Without the cache, scripts re-query the models through [Ollama](https://ollama.com)
(`llama3.1:8b`, `qwen2.5:14b`, `qwen3:14b`, `nomic-embed-text`); this takes hours on one GPU and gives slightly
different numbers.

| Number | Command |
|---|---|
| Base system on the held-out puzzles | `python run_pilot.py round --round 1 --phase test` and `--phase extra` |
| The model playing alone | `python run_pilot.py p0 --splits test,extra` |
| Best combination (34.6% / 36.3%) | `cd experiments/01_model_vs_system && python mix_eval.py` |
| Perfect ranking (21% to 57%) | `cd experiments/02_two_hurdles && python scorer_ceiling.py` |
| Recall at 6 to 36 attempts | `cd experiments/02_two_hurdles && python second_suggester.py` |
| Decoy outscores a real group (60%) | `cd experiments/02_two_hurdles && python stack_eval.py dev` |
| Kinds of misdirection | `cd experiments/03_misdirection && python taxonomy_counts.py` |
| Control boards (21% to 37%) | `cd experiments/04_control_boards && python decoy.py play` |
| Candidate improvements | `cd experiments/06_candidate_improvements && python step1.py && python step3.py C E` |
| Report figures | `python report/make_figs.py` |

**Puzzles.** All 1,208 puzzles are included in `data/connections-data/data/all_puzzles.jsonl`, copied unchanged
from [CSymes/connections-data](https://github.com/CSymes/connections-data) at commit `5554bd9` (2023-06-12 to
2026-10-01). `data/SOURCE.json` gives the full commit and the file's SHA-256 hash. `splits/splits.json` says which
puzzles are in each set. The puzzles are New York Times content, taken from a public archive that states no
license; this repository is kept private for that reason.
