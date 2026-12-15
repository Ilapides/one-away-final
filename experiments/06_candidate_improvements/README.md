# 06 Screen of candidate improvements (report 5.7)

**Question.** Which of five further ideas improves the best-guess player on development puzzles?

**Rule, fixed before the runs.** A candidate qualifies if its best-guess win rate is at least the baseline's
(two models plus wordplay code, no checker; scorer refit on the 120 training puzzles).

| Command | What it does | Output (`results/06_candidate_improvements/`) |
|---|---|---|
| `python step1.py` | Baseline, A (swap after one away), B (five-fit flag), the pairs C checks, and the CPU check for D | `data/` |
| `python d0.py dev` | D's check with full embeddings (GPU for missing word vectors) | `data/D0_*.json` |
| `python gpu_runs.py C dev 2`, `python gpu_runs.py E dev` | Model calls for C (Qwen3 14B reasoning check) and E (assume and split); train-fit as well | `out/` |
| `python step3.py C E` | Refit the scorer with C's and E's features and replay the games | `data/C_*.json`, `data/E_*.json` |

**Result.** A +1 [−2, +5]; B −1 [−6, +4]; C +3 [0, +7]; D not run (1 new real group, below the 3 required);
E −3 [−7, 0]. Only C qualifies.
