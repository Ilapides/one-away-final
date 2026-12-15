# 01 Model alone vs system (report 5.2)

**Question.** How much does the system add to the same small model, and how far do the best additions go?

| Script | What it does | Output (`results/01_model_vs_system/`) |
|---|---|---|
| `../../run_pilot.py` | Base system: candidates, scorer, belief tracker, players; also the model playing alone (`p0`) | `results/round1/`, `results/p0_llama3.1_8b/` |
| `mix_eval.py` | On the 350 held-out puzzles: one model vs two at equal attempts, with and without wordplay code, and the 14B checker on top | `mix_eval.json` |
| `pooled_dev2.py` | Wins when the original and the fresh rerun's model outputs are pooled | `pooled_dev2.json` |

`replication/` holds the summaries of the rerun with fresh model outputs (5–6 Dec). `pooled_dev2.py` needs that
rerun's response cache in `cache_replication/` (105 MB, provided separately).

**Result.** Model alone 6.0%, greedy 11.1%, best-guess 20.6%, best combination 34.6% (best-guess) and 36.3%
(look-ahead). Rerun: best-guess beats greedy by +12.9 [9.4, 16.3].
