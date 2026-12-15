# 05 Dimensions of the problem (report 5.6)

All on development puzzles unless stated. Outputs are in the matching folder under `results/05_dimensions/`.

| Folder | Question | Scripts | Result |
|---|---|---|---|
| `model_and_scorer/` | Does a bigger model suggest better? Does a more flexible scorer rank better? | `recall_curve.py`, `scorer_class.py` | Recall 29% (3B), 40.5% (8B), 38% (14B). Trees: AUC 0.84 vs 0.82, wins 18% vs 21% |
| `checker/` | Can a model check whether four words really form a group? | `verify.py` (GPU), `verify_think.py` (GPU), `analyze.py`, `analyze_think.py` | 8B rates about 95% of real and wrong groups as fitting; 14B 67% vs 20%; Qwen3 14B reasoning 86% vs 37% |
| `wordplay_code/` | Can code find compound, sound-alike, anagram and hidden-word groups? | `gen_compound.py`, `gen_wordplay.py` | Covers 11% of purple groups with few false candidates |
| `purple_prompts/` | Do prompts aimed at wordplay help? | `purple_prompts.py` (GPU), `analyze_expand.py`, `sampling_buckets.py`, `purple_types.py` | A wordplay-only prompt found 2 of 100 purple groups |
| `re_asking/` | Does asking again on the remaining words help? | `residual.py` (GPU), `residual_recall.py`, `residual_play.py`, `residual_play350.py` | 86% of real groups suggested with 8 words left vs 40.5% on the full board; held-out +4.6 [+0.6, +8.6] for look-ahead |
| `similarity_model/` | Does a different embedding model help? | `embed_swap.py` (GPU), `analyze_swap.py` | Qwen3-Embedding 0.6B: 18% vs 21%, −3 [−10, +3] |

The attempts comparison (6 to 36) is in `02_two_hurdles/second_suggester.py`; model samples are drawn with
`shared/sample_more.py`.
