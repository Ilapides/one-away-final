"""Decision policies. P1-P3 take the SAME 1820-vector of group probabilities."""
from __future__ import annotations

import json
import re

import numpy as np

from . import llm
from .belief import CORRECT, ONE_AWAY, WRONG, Belief, get_space
from .game import GameState
from .subsets import MASKS, SUBSETS, sid


def _valid_mask(state: GameState) -> np.ndarray:
    solved_mask = sum(1 << w for w in state.solved_words)
    ok = (MASKS & solved_mask) == 0
    ok[list(state.guessed)] = False
    return ok


class Greedy:
    """P1: highest-scoring group disjoint from solved words and not yet guessed."""
    name = "P1_greedy"

    def __init__(self, probs: np.ndarray, tiebreak: np.ndarray):
        self.order = np.lexsort((-tiebreak, -probs))  # score desc, then embedding cohesion desc

    def start(self, state):
        self.last_info = {}

    def choose(self, state):
        ok = _valid_mask(state)
        return int(next(i for i in self.order if ok[i]))

    def observe(self, state, g, fb):
        pass


class BeliefMAP:
    """P2: submit the group with the highest posterior marginal."""
    name = "P2_map"

    def __init__(self, probs: np.ndarray, tiebreak: np.ndarray):
        self.probs, self.tiebreak = probs, tiebreak

    def start(self, state):
        self.belief = Belief(get_space(16), self.probs)
        self.last_info = {}

    def _pick(self, m, state):
        m = m.copy()
        m[~_valid_mask(state)] = -1
        top = np.flatnonzero(m >= m.max() - 1e-12)
        return int(max(top, key=lambda i: (self.probs[i], self.tiebreak[i])))

    def choose(self, state):
        m = self.belief.marginals()
        g = self._pick(m, state)
        self.last_info = {"marginal": round(float(m[g]), 4), "n_alive": len(self.belief)}
        return g

    def observe(self, state, g, fb):
        self.belief.update(g, fb)


class Lookahead(BeliefMAP):
    """P3: depth-limited expectimax over the top-k groups by marginal; the value is
    P(win within the remaining mistakes), with exact MAP-policy evaluation at the leaves.

    Search runs on the top `max_parts` partitions (renormalized) for speed; branches
    whose reach probability falls below `tau` use the top-partition mass as a cheap
    value estimate.
    """
    name = "P3_lookahead"

    def __init__(self, probs, tiebreak, k: int = 12, depth: int = 1, max_parts: int = 20000, tau: float = 1e-3):
        super().__init__(probs, tiebreak)
        self.k, self.depth, self.max_parts, self.tau = k, depth, max_parts, tau

    # --- search helpers operating on (parts, w) arrays -------------------------------
    def _children(self, parts, w, g):
        mo = self.inter[g][parts].max(1)
        for outcome, mask in ((CORRECT, mo == 4), (ONE_AWAY, mo == 3), (WRONG, mo <= 2)):
            p = w[mask].sum()
            if p > 1e-12:
                yield outcome, p, parts[mask], w[mask] / p

    def _marg(self, parts, w):
        return np.bincount(parts.ravel(), weights=np.repeat(w, 4), minlength=1820)

    def _candidates(self, parts, w, solved, k):
        m = self._marg(parts, w)
        m[list(solved)] = -1
        m[m <= 1e-12] = -1
        top = np.argsort(-m)[:k]
        return [int(g) for g in top if m[g] > 0], m

    def _q(self, parts, w, g, mistakes_left, solved, depth, reach):
        val = 0.0
        for outcome, p, cp, cw in self._children(parts, w, g):
            if outcome == CORRECT:
                val += p * self._v(cp, cw, mistakes_left, solved | {g}, depth, reach * p)
            else:
                val += p * self._v(cp, cw, mistakes_left - 1, solved, depth, reach * p)
        return val

    def _v(self, parts, w, mistakes_left, solved, depth, reach):
        if len(solved) >= 3 or len(parts) == 1:
            return 1.0 if mistakes_left > 0 else 0.0
        if mistakes_left <= 0:
            return 0.0
        self.nodes += 1
        if reach < self.tau:
            return float(w.max())
        k = self.k if depth > 0 else 1   # depth exhausted -> MAP rollout
        cands, _ = self._candidates(parts, w, solved, k)
        return max(self._q(parts, w, g, mistakes_left, solved, max(depth - 1, 0), reach) for g in cands)

    def choose(self, state):
        self.inter = self.belief.space.inter
        tb = self.belief.truncated(self.max_parts)
        parts, w = tb.parts, tb.weights
        # posterior mass covered by the truncated set (before renormalization)
        kept = np.isin(self.belief.idx, tb.idx) if len(self.belief) > self.max_parts else None
        tb_logw_mass = 0.0 if kept is None else np.log(self.belief.weights[kept].sum())
        solved = set(state.solved)
        cands, m_trunc = self._candidates(parts, w, solved, self.k)
        m_full = self.belief.marginals()
        ok = _valid_mask(state)
        cands = [g for g in cands if ok[g]] or [BeliefMAP._pick(self, m_full, state)]
        self.nodes = 0
        q = {g: self._q(parts, w, g, state.mistakes_left, solved, self.depth - 1, 1.0) for g in cands}
        best = max(cands, key=lambda g: (round(q[g], 9), m_full[g]))
        map_g = cands[0]
        self.last_info = {"marginal": round(float(m_full[best]), 4), "q": round(q[best], 4),
                          "q_map": round(q[map_g], 4), "deviates_from_map": best != map_g,
                          "n_alive": len(self.belief), "trunc_mass": round(float(np.exp(tb_logw_mass)), 4),
                          "nodes": self.nodes}
        return best


# ---------------------------------------------------------------------------------------
# P0: LLM plays alone with text feedback
# ---------------------------------------------------------------------------------------
P0_PROMPT_VERSION = "p0_v1"
P0_SCHEMA = {
    "type": "object",
    "properties": {"reasoning": {"type": "string"}, "group": {"type": "array", "items": {"type": "string"}}},
    "required": ["reasoning", "group"],
}
P0_RULES = (
    "You are playing the New York Times Connections puzzle. The board has 16 words that form exactly 4 "
    "hidden groups of 4 words sharing a specific connection (meanings, categories, or wordplay such as "
    "words completing a phrase, homophones, hidden words). Beware of red herrings: words that seem to fit "
    "several groups. Each turn you submit ONE group of 4 words. Feedback is 'correct', 'one away' (3 of "
    "your 4 words belong to the same group) or 'wrong'. Four mistakes end the game. You may not submit "
    "a group you already tried. Think briefly, then answer."
)
FB_TEXT = {CORRECT: "correct", ONE_AWAY: "one away", WRONG: "wrong", "invalid": "invalid guess (counted as a mistake)"}


class LLMOnly:
    name = "P0_llm"

    def __init__(self, model: str = "llama3.1:8b", prompt_version: str = P0_PROMPT_VERSION, max_retries: int = 2):
        self.model, self.pv, self.max_retries = model, prompt_version, max_retries

    def start(self, state):
        self.last_info = {}

    def _state_text(self, state: GameState) -> str:
        words = state.puzzle.words
        rem = ", ".join(words[i] for i in state.remaining_words)
        lines = [f"Remaining words: {rem}", f"Mistakes remaining: {state.mistakes_left}"]
        if state.solved:
            lines.append("Solved groups: " + "; ".join(", ".join(words[i] for i in SUBSETS[s]) for s in state.solved))
        if state.history:
            lines.append("Your previous guesses:")
            for h in state.history:
                guess = ", ".join(h["guess"]) if h["guess"] else "(invalid)"
                lines.append(f"- {guess} -> {FB_TEXT[h['feedback']]}")
        lines.append('Reply in JSON: {"reasoning": "<one or two sentences>", "group": ["W1", "W2", "W3", "W4"]}')
        return "\n".join(lines)

    def _parse(self, text: str, state: GameState):
        words = state.puzzle.words
        lookup = {re.sub(r"[^A-Z0-9]", "", w.upper()): i for i, w in enumerate(words)}
        try:
            obj = json.loads(text)
            raw = obj.get("group", []) if isinstance(obj, dict) else []
        except json.JSONDecodeError:
            raw = re.findall(r'"([^"]*)"', text.split('"group"')[-1]) if '"group"' in text else []
        idx = [lookup.get(re.sub(r"[^A-Z0-9]", "", str(w).upper())) for w in raw]
        rem = set(state.remaining_words)
        if len(raw) != 4 or None in idx or len(set(idx)) != 4:
            return None, "Your group must contain exactly 4 different words from the remaining words."
        if not set(idx) <= rem:
            return None, "You used a word that is not among the remaining words."
        g = sid(idx)
        if g in state.guessed:
            return None, "You already tried that exact group. Submit a different group."
        return g, None

    def choose(self, state):
        msgs = [{"role": "system", "content": P0_RULES}, {"role": "user", "content": self._state_text(state)}]
        tag = f"{state.puzzle.pid}_t{len(state.history)}"
        for attempt in range(self.max_retries + 1):
            text = llm.chat(msgs, model=self.model, tag=tag, prompt_version=f"{self.pv}_{self.model}", sample=0,
                            temperature=0.0, fmt=P0_SCHEMA, num_predict=400)
            g, err = self._parse(text, state)
            if g is not None:
                self.last_info = {"retries": attempt}
                return g
            msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": err + " Try again."}]
        self.last_info = {"retries": self.max_retries + 1, "raw": text[:300]}
        return None

    def observe(self, state, g, fb):
        pass
