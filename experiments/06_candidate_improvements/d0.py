"""D0 with full embeddings (GPU: nomic-embed-text for transformed words missing from the cache).
  d0.py SPLIT   writes data/D0_top5_{SPLIT}.json (top 5 transformed 4-sets per puzzle, pooled across operations)
                and, for dev, data/D0_letter_ops_recall_full.json with the go/no-go for D.
Same operations and similarity rule as step1.run_D0; the only change is that missing vectors are computed."""
import sys as _sys, pathlib as _pl  # repository-relative paths
_E = next(_p for _p in _pl.Path(__file__).resolve().parents if _p.name == "experiments")
_sys.path[:0] = [str(_E.parent), str(_E / "shared"), str(_E / "05_dimensions" / "checker")]
import paths as _P  # noqa: E402
import itertools, json, sys, time
import numpy as np
from wordfreq import zipf_frequency  # noqa: E402
import pronouncing  # noqa: E402
from common import DATA, base_feats, sid  # noqa: E402
from src import llm  # noqa: E402
from src.candidates import EMBED_MODEL, EMBED_PREFIX  # noqa: E402

ok = lambda w: len(w) >= 3 and zipf_frequency(w, "en") >= 2.5  # noqa: E731


def homophones(w):
    out = set()
    for ph in pronouncing.phones_for_word(w)[:2]:
        out |= {x for x in pronouncing.search("^" + ph + "$") if x != w and "'" not in x}
    return {x for x in out if ok(x)}


OPS = {
    "drop_first": lambda w: {w[1:]} if ok(w[1:]) else set(),
    "drop_last": lambda w: {w[:-1]} if ok(w[:-1]) else set(),
    "reverse": lambda w: {w[::-1]} if w[::-1] != w and ok(w[::-1]) else set(),
    "hidden": lambda w: {w[i:j] for i in range(len(w)) for j in range(i + 3, len(w) + 1) if (i, j) != (0, len(w)) and ok(w[i:j])},
    "homophone": homophones,
}


def main(split):
    ftr, fdv = base_feats()
    feats = fdv if split == "dev" else ftr
    t0, n_embedded = time.time(), 0
    per_puzzle, top5_all, found, found_new = {}, [], set(), []
    for f in feats:
        words = [w.lower().replace(" ", "") for w in f.puzzle.words]
        cands = set(int(i) for i in f.ids)
        tw_all = {op: [sorted(fn(w), key=lambda x: -zipf_frequency(x, "en")) for w in words] for op, fn in OPS.items()}
        vocab = sorted({x for tw in tw_all.values() for t in tw for x in t[:1]})
        vecs = dict(zip(vocab, llm.embed(vocab, model=EMBED_MODEL, prefix=EMBED_PREFIX))) if vocab else {}
        n_embedded += len(vocab)
        scored = []
        for op, tw in tw_all.items():
            best = [(t[0], np.array(vecs[t[0]]) / np.linalg.norm(vecs[t[0]])) if t else None for t in tw]
            idx = [i for i, b in enumerate(best) if b is not None]
            for q in itertools.combinations(idx, 4):
                V = np.array([best[i][1] for i in q])
                scored.append((float((V @ V.T)[np.triu_indices(4, 1)].mean()), op, q, [best[i][0] for i in q]))
        # top 5 per operation for the recall check; top 5 overall for D
        truth = {sid(t): lvl for lvl, t in enumerate(f.puzzle.groups)}
        for op in OPS:
            for s, _, q, tr in sorted([x for x in scored if x[1] == op], key=lambda x: -x[0])[:5]:
                g = sid(q)
                if g in truth:
                    found.add((f.puzzle.pid, truth[g]))
                    if g not in cands:
                        found_new.append({"pid": f.puzzle.pid, "op": op, "colour": truth[g],
                                          "words": [f.puzzle.words[i] for i in q], "transformed": tr})
        top = sorted(scored, key=lambda x: -x[0])[:5]
        top5_all += [{"pid": f.puzzle.pid, "sid": sid(q), "op": op, "sim": s, "words": [f.puzzle.words[i] for i in q],
                      "transformed": tr, "is_true": sid(q) in truth} for s, op, q, tr in top]
    (DATA / f"D0_top5_{split}.json").write_text(json.dumps(top5_all, indent=1))
    if split == "dev":
        uniq = {(g["pid"], g["colour"]) for g in found_new}
        res = {"run": "D0_letter_ops_recall_full", "n_puzzles": len(feats), "real_groups_in_top5_of_an_op": len(found),
               "of_which_not_found_by_any_current_suggester": len(uniq),
               "purple_among_those": sum(1 for _, c in uniq if c == 3), "go_for_gpu_part_D": len(uniq) >= 3,
               "true_groups_in_overall_top5_sent_to_D": sum(g["is_true"] for g in top5_all),
               "recovered": found_new, "words_embedded": n_embedded, "seconds": time.time() - t0}
        (DATA / "D0_letter_ops_recall_full.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "recovered"}), flush=True)
    print(f"[D0 {split}] {len(top5_all)} groups, {n_embedded} words embedded, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
