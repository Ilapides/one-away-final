"""Neural candidate generation: an LLM suggester plus an embedding suggester."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from . import llm
from .data import Puzzle
from .subsets import MEMBERS, N_SUBSETS, sid

SUGGEST_MODEL = "llama3.1:8b"
EMBED_MODEL = "nomic-embed-text"
EMBED_PREFIX = "clustering: "
N_SAMPLES = 3
TEMPERATURE = 0.8
N_EMBED = 30  # top-N subsets by mean pairwise cosine
PROMPT_VERSION = "suggest_v2"

SUGGEST_SCHEMA = {
    "type": "object",
    "properties": {"groups": {"type": "array", "items": {
        "type": "object",
        "properties": {"category": {"type": "string"}, "words": {"type": "array", "items": {"type": "string"}}},
        "required": ["category", "words"]}}},
    "required": ["groups"],
}


_SYSTEM = {"role": "system", "content": "You are an expert solver of the New York Times Connections word puzzle."}
_INTRO = (
    "The 16 words split into exactly 4 hidden groups of 4 words. Connections can be meanings "
    "(synonyms, members of a category) or wordplay (words that complete a phrase like FIRE___, "
    "homophones, hidden words, anagrams, letter patterns). Puzzles contain red herrings: words "
    "that seem to fit more than one group.\n\n"
)
_JSON_GROUPS = 'Respond in JSON: {"groups": [{"category": "...", "words": ["W1", "W2", "W3", "W4"]}, ...]}'


def _brainstorm(n_lo: int, n_hi: int, coverage: str) -> str:
    return (f"Brainstorm {n_lo} to {n_hi} DIFFERENT candidate groups of exactly 4 words from the list. Never "
            "repeat a group. Candidate groups may share words: include alternative groupings for "
            f"ambiguous words, and {coverage}. Give each group "
            "a short, specific category name (e.g. \"FISH\", \"___BALL\", \"SYNONYMS FOR ANGRY\"). "
            "Use the words exactly as written.\n\n")


def suggest_prompt(words: list[str], version: str = PROMPT_VERSION) -> list[dict]:
    board = ", ".join(words)
    head = f"Here are the 16 words of a Connections puzzle:\n{board}\n\n"
    if version == "suggest_v2":
        body = _brainstorm(15, 20, "try to cover every word on the board at least once")
    elif version == "suggest_v3a":  # (a) more groups per sample
        body = _brainstorm(25, 30, "try to cover every word on the board at least once")
    elif version == "suggest_v3b":  # (b) every word in at least 2 groups
        body = _brainstorm(15, 20, "make sure EVERY one of the 16 words appears in at least 2 of your "
                                   "groups (so each word gets at least two possible interpretations)")
    elif version == "suggest_v1":
        return [_SYSTEM, {"role": "user", "content": (
            f"{head}The 16 words split into exactly 4 hidden groups of 4 words. Each group shares a specific "
            "connection, for example: synonyms, members of a category, words that complete a phrase "
            "(___ + word or word + ___), homophones, hidden words, anagrams, or wordplay. Puzzles contain "
            "red herrings: words that seem to fit more than one group.\n\n"
            "List 15 to 20 plausible candidate groups of exactly 4 words from the list. Candidate groups "
            "may overlap: include alternative groupings for ambiguous words. Give each group a specific "
            "category name. Use the words exactly as written.\n\n" + _JSON_GROUPS)}]
    else:
        raise ValueError(version)
    return [_SYSTEM, {"role": "user", "content": head + _INTRO + body + _JSON_GROUPS}]


# (c) categories first, then members: two calls per sample
CATEGORY_SCHEMA = {"type": "object", "properties": {"categories": {"type": "array", "items": {"type": "string"}}},
                   "required": ["categories"]}


def categories_prompt(words: list[str]) -> list[dict]:
    board = ", ".join(words)
    return [_SYSTEM, {"role": "user", "content": (
        f"Here are the 16 words of a Connections puzzle:\n{board}\n\n" + _INTRO +
        "Step 1 only: list 12 to 15 DIFFERENT possible connections (category names) that could link at "
        "least 4 of these words. Include both meaning-based and wordplay categories, and include red-herring "
        "categories that fit more than 4 words. Be specific (e.g. \"___BALL\", \"SYNONYMS FOR ANGRY\", "
        "\"HOMOPHONES OF LETTERS\").\n\n"
        'Respond in JSON: {"categories": ["...", "..."]}')}]


def members_prompt(words: list[str], cats: list[str]) -> list[dict]:
    board = ", ".join(words)
    cat_list = "\n".join(f"- {c}" for c in cats)
    return [_SYSTEM, {"role": "user", "content": (
        f"Here are the 16 words of a Connections puzzle:\n{board}\n\n"
        f"Candidate categories:\n{cat_list}\n\n"
        "For EACH category, pick the 4 words from the board that fit it best. If more than 4 words fit, "
        "also give a second, different group of 4 for that category. Use the words exactly as written.\n\n"
        + _JSON_GROUPS)}]


def _norm(w: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", w.upper())


def _match(w, lookup: dict[str, int], fuzzy: bool) -> int | None:
    n = _norm(str(w))
    if n in lookup:
        return lookup[n]
    if fuzzy and len(n) >= 3:  # plural/singular near-misses (ROW -> ROWS, BOOTS -> BOOT)
        alts = {n + "S", n + "ES", n[:-1] if n.endswith("S") else None, n[:-2] if n.endswith("ES") else None}
        hits = {lookup[a] for a in alts if a and a in lookup}
        if len(hits) == 1:
            return hits.pop()
    return None


def parse_groups(text: str, words: list[str], fuzzy: bool = True) -> list[tuple[tuple[int, ...], str]]:
    """Parse an LLM reply into (sorted word-index tuple, category) pairs.

    Tolerates malformed JSON (falls back to regex over quoted strings), matches words
    case- and punctuation-insensitively (plus unambiguous plural/singular near-misses),
    drops any word not on the board, and keeps only groups with exactly 4 distinct words.
    """
    lookup = {_norm(w): i for i, w in enumerate(words)}
    raw_groups = []
    try:
        obj = json.loads(text)
        items = obj.get("groups", []) if isinstance(obj, dict) else obj
        for it in items:
            if isinstance(it, dict):
                raw_groups.append((it.get("words", []), str(it.get("category", "")).strip()))
    except (json.JSONDecodeError, AttributeError, TypeError):
        for m in re.finditer(r'"category"\s*:\s*"([^"]*)"\s*,\s*"words"\s*:\s*\[([^\]]*)\]', text):
            raw_groups.append((re.findall(r'"([^"]*)"', m.group(2)), m.group(1).strip()))
    out = []
    for ws, cat in raw_groups:
        if not isinstance(ws, list):
            continue
        idx = {m for m in (_match(w, lookup, fuzzy) for w in ws) if m is not None}
        if len(idx) == 4:
            out.append((tuple(sorted(idx)), cat))
    return out


@dataclass
class CandidateSet:
    pid: str
    # per subset id: features gathered from both sources
    llm_votes: dict[int, int] = field(default_factory=dict)       # samples proposing it (0..N_SAMPLES)
    llm_mentions: dict[int, int] = field(default_factory=dict)    # total mentions incl. duplicates
    llm_cats: dict[int, list[str]] = field(default_factory=dict)
    emb_rank: dict[int, int] = field(default_factory=dict)        # 0-based rank among top-N
    n_parsed: list[int] = field(default_factory=list)            # valid groups per sample

    @property
    def ids(self) -> list[int]:
        return sorted(set(self.llm_votes) | set(self.emb_rank))


def llm_suggest(p: Puzzle, n_samples: int = N_SAMPLES, model: str = SUGGEST_MODEL,
                prompt_version: str = PROMPT_VERSION) -> list[list[tuple[tuple[int, ...], str]]]:
    return [llm_suggest_sample(p, s, model, prompt_version) for s in range(n_samples)]


def llm_suggest_sample(p: Puzzle, s: int, model: str = SUGGEST_MODEL, prompt_version: str = PROMPT_VERSION,
                       fuzzy: bool = True) -> list[tuple[tuple[int, ...], str]]:
    """One cached suggester sample (sample index s doubles as the sampling seed)."""
    words = list(p.words)
    pv = f"{prompt_version}_{model}"
    if prompt_version == "suggest_v3c":
        text = llm.chat(categories_prompt(words), model=model, tag=p.pid + "_cats", prompt_version=pv, sample=s,
                        temperature=TEMPERATURE, fmt=CATEGORY_SCHEMA, num_predict=600)
        try:
            cats = [str(c) for c in json.loads(text).get("categories", [])][:16]
        except (json.JSONDecodeError, AttributeError):
            cats = re.findall(r'"([^"]{2,60})"', text)[1:17]
        text = llm.chat(members_prompt(words, cats), model=model, tag=p.pid, prompt_version=pv, sample=s,
                        temperature=TEMPERATURE, fmt=SUGGEST_SCHEMA)
    else:
        text = llm.chat(suggest_prompt(words, prompt_version), model=model, tag=p.pid, prompt_version=pv,
                        sample=s, temperature=TEMPERATURE, fmt=SUGGEST_SCHEMA,
                        num_predict=3072 if prompt_version == "suggest_v3a" else 2048)
    return parse_groups(text, words, fuzzy)


def word_embeddings(p: Puzzle) -> np.ndarray:
    vecs = np.array(llm.embed([w.lower() for w in p.words], model=EMBED_MODEL, prefix=EMBED_PREFIX))
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def subset_cohesion(sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and min pairwise cosine for all 1820 subsets.

    With only 1820 subsets an exhaustive scan is cheaper and exact, so no
    nearest-neighbour pruning is needed.
    """
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    vals = np.stack([sim[MEMBERS[:, a], MEMBERS[:, b]] for a, b in pairs], axis=1)
    return vals.mean(1), vals.min(1)


def build_candidates(p: Puzzle, samples, emb_mean: np.ndarray, n_embed: int = N_EMBED) -> CandidateSet:
    cs = CandidateSet(p.pid)
    for groups in samples:
        cs.n_parsed.append(len(groups))
        seen = set()
        for g, cat in groups:
            i = sid(g)
            cs.llm_mentions[i] = cs.llm_mentions.get(i, 0) + 1
            cs.llm_cats.setdefault(i, []).append(cat)
            if i not in seen:
                cs.llm_votes[i] = cs.llm_votes.get(i, 0) + 1
                seen.add(i)
    for r, i in enumerate(np.argsort(-emb_mean)[:n_embed]):
        cs.emb_rank[int(i)] = r
    return cs


def recall(p: Puzzle, ids) -> list[bool]:
    s = set(ids)
    return [sid(g) in s for g in p.groups]


assert N_SUBSETS == 1820
