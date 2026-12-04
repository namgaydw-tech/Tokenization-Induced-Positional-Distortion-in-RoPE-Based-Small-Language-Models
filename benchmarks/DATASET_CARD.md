# RoPE-PosDist-Bench — Development Card

The pilot generator produces 6,000 evaluation records across six generated
styles, paired by shared anchors, answer and task structure. Domains describe
the style of generation. All templates are reserved for evaluation and do not
occur in the separately versioned Phase I generator.

Raw and tokenizer-derived data are stored in separate Parquet files, keyed by
sample ID. Prompt variants use equal-length distractors and differ in
punctuation and character runs. Treat tokenization differences as measured
outcomes. Increasing `--per-domain` scales generation after pilot validation.
External-source redistribution requires separate review.

The v2 raw artifact is `D:/RoPE_Research/datasets/posdist-006-v2/raw.parquet`.
Its SHA-256 is
`01efd986ab41b3d594a780db7ddd9d6859aa85786dbcf221fbcb9c662495b27e`.

