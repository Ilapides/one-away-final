"""Per-round configuration. Rounds may only change these knobs (see RESEARCH_LOG.md)."""

ROUNDS = {
    1: dict(
        suggest_model="llama3.1:8b",
        # pre-round-1 change (train-only ablation): pool two prompts for diversity
        prompts=(("suggest_v3b", 3), ("suggest_v3c", 3)),
        n_embed=100,
        train_fit_n=120,  # compute-budget change: scorer/ε fit on a seeded random 120 of train
        features="v1",
        eps_method="per_subset_rate",
        lookahead_k=12,
        lookahead_depth=2,
    ),
}

P0_MODEL = "llama3.1:8b"
