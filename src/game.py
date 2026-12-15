"""Connections game simulator shared by all policies."""
from __future__ import annotations

from dataclasses import dataclass, field

from .belief import CORRECT, ONE_AWAY, WRONG, feedback
from .data import Puzzle
from .subsets import SUBSETS, sid

MAX_MISTAKES = 4
INVALID = "invalid"


@dataclass
class GameState:
    puzzle: Puzzle
    solved: list[int] = field(default_factory=list)     # subset ids solved, in order
    guessed: set[int] = field(default_factory=set)      # every submitted subset id
    mistakes: int = 0
    history: list[dict] = field(default_factory=list)

    @property
    def solved_words(self) -> set[int]:
        return {w for s in self.solved for w in SUBSETS[s]}

    @property
    def remaining_words(self) -> list[int]:
        sw = self.solved_words
        return [i for i in range(16) if i not in sw]

    @property
    def mistakes_left(self) -> int:
        return MAX_MISTAKES - self.mistakes


def play(puzzle: Puzzle, policy) -> dict:
    """Play one game. policy.choose(state) -> subset id, or None for an invalid guess
    (only the LLM-only policy produces those; it counts as a mistake).
    The last group is auto-completed once three are solved (it is always correct)."""
    state = GameState(puzzle)
    truth = puzzle.groups
    policy.start(state)
    while len(state.solved) < 3 and state.mistakes < MAX_MISTAKES:
        g = policy.choose(state)
        if g is None:
            fb = INVALID
        else:
            assert g not in state.guessed, "resubmitting a guessed group is not allowed"
            assert not (set(SUBSETS[g]) & state.solved_words), "guess uses solved words"
            fb = feedback(SUBSETS[g], truth)
            state.guessed.add(g)
        entry = {"turn": len(state.history), "guess": None if g is None else [puzzle.words[i] for i in SUBSETS[g]],
                 "feedback": fb, **getattr(policy, "last_info", {})}
        state.history.append(entry)
        if fb == CORRECT:
            state.solved.append(g)
        else:
            state.mistakes += 1
        if g is not None:
            policy.observe(state, g, fb)
    won = len(state.solved) == 3
    if won:
        last = tuple(state.remaining_words)
        state.solved.append(sid(last))
        state.history.append({"turn": len(state.history), "guess": [puzzle.words[i] for i in last],
                              "feedback": CORRECT, "auto": True})
    return {"pid": puzzle.pid, "won": won, "mistakes": state.mistakes, "groups_solved": len(state.solved),
            "solved_levels": [next(l for l, t in enumerate(puzzle.groups) if sid(t) == s) for s in state.solved],
            "history": state.history}


__all__ = ["play", "GameState", "INVALID", "CORRECT", "ONE_AWAY", "WRONG", "MAX_MISTAKES"]
