# 04 Control boards (report 5.5)

**Question.** How much do the editor's deliberate decoys cost?

| Command | What it does | Output (`results/04_control_boards/`) |
|---|---|---|
| `python decoy.py build` | 100 boards, each from four groups of four different development puzzles | `boards.json` |
| `python decoy.py suggest` | Model suggestions and embeddings for the new boards (GPU) | `cand/` |
| `python decoy.py play` | Same scorer and players as the base system | `result.json` |

**Result.** Best-guess wins 21% on the real puzzles, 37% on control boards; groups solved per game 1.55 to
2.18; purple groups suggested 22% to 37%.
