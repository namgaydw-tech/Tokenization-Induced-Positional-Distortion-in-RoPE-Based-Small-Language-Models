# Preliminary Literature and Novelty Verification

## Verified foundation

RoPE is attributed to Su et al. (2021), arXiv:2104.09864. The paper derives
relative-position dependence through rotations. BPE for open-vocabulary NMT is
documented by Sennrich, Haddow, and Birch (ACL 2016, DOI
10.18653/v1/P16-1162). WordPiece is traced to Schuster and Nakajima (ICASSP
2012). Unigram segmentation is documented by Kudo (ACL 2018), and SentencePiece
by Kudo and Richardson (EMNLP System Demonstrations 2018, DOI
10.18653/v1/D18-2012).

## Novelty risk

This initial search is insufficient to claim that character-derived continuous
coordinates inside RoPE are new. Adjacent areas include continuous/fractional
positions, RoPE rescaling and interpolation, tokenizer-free byte/character
models, and tokenization-invariant representations. The phrase “CA-RoPE” is a
provisional project label, not a novelty claim. The defensible contribution may
instead be a controlled cross-domain benchmark and empirical comparison.

Before submission, query ACL Anthology, arXiv, IEEE Xplore, ACM DL, Springer,
NeurIPS, ICML, and ICLR for concept-level synonyms and conduct backward/forward
citation chasing. Record search dates and exclusion reasons.

## Dataset license findings

- FineWeb-Edu’s official dataset card reports ODC-By 1.0 plus Common Crawl terms.
- Loghub’s official repository permits research/academic use with repository
  reference and citation; this is a custom restriction and is not equivalent to
  MIT/BSD. Redistribution requires a separate record-level review.
- The current smoke corpus downloads neither source and is MIT-licensed generated
  content. These findings are candidate-source notes, not approval to redistribute.

## Targeted follow-up (2026-12-04)

- Selialia, Nzeyimana and Anwar explicitly study tokenization-induced distance
  distortion in long-context multilingual translation. DCARPE conditions
  position bias on sequence length and fragmentation. The overlap is direct at
  the problem level. This project tests cumulative decoded-character positions
  and matched positional controls in a small causal model across domains.
  [ACL 2026](https://aclanthology.org/2026.acl-long.1696/)
- Position Interpolation rescales token indices inside RoPE and supplies an
  established comparison for global frequency rescaling.
  [Chen et al.](https://arxiv.org/abs/2306.15595)
- Position Engineering changes logical positions at inference while preserving
  the text. Token-Conditioned RoPE explores alternative rotations and reports
  mixed outcomes. These studies motivate controls and a cautious interpretation.
  [He et al.](https://aclanthology.org/2024.emnlp-main.417/)
  [Token-Conditioned RoPE](https://aclanthology.org/2026.insights-1.13/)
- Word-pooled tokenization and token-internal position awareness use
  character information at different stages of the model. They support
  including tokenizer and granularity controls.
  [Word-pooled tokenization](https://aclanthology.org/2023.findings-emnlp.662/)
  [Token-internal position awareness](https://aclanthology.org/2025.acl-long.194/)

The planned contribution is the controlled cross-domain benchmark and
comparison. Priority for character-coordinate RoPE remains unresolved.

## External pilot source verification

FineWeb-Edu uses the versioned Hugging Face shard with its published ODC-By
terms. The code loaders select Python files from pinned NumPy, pandas and
CPython revisions with their repository license notices. GSM8K uses the MIT
training JSONL and reserves the upstream test text for overlap checks. PLOS
abstracts use DOI provenance, record hashes and attribution under PLOS terms.
Loghub data is research-use material from the pinned GitHub fixtures and
versioned Zenodo archive. All external text stays in local research artifacts.

- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
  and [GSM8K](https://huggingface.co/datasets/openai/gsm8k)
- [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt),
  [pandas license](https://github.com/pandas-dev/pandas/blob/main/LICENSE),
  and [CPython license](https://github.com/python/cpython/blob/main/LICENSE)
- [PLOS API](https://api.plos.org/text-and-data-mining.html),
  [PLOS terms](https://plos.org/terms-of-use/),
  and [Loghub archive terms](https://zenodo.org/records/8196385)

## Phase V interpretation of DCARPE

Selialia, Nzeyimana and Anwar form an input-level feature vector from
tokenized length and subwords per word. A gated MLP maps those features to a
per-head coefficient on a linear relative-distance attention bias. Their
translation encoder observes the entire source sequence. CA-RoPE instead
rotates queries and keys at cumulative decoded-prefix coordinates, with a
fixed training-derived scale. Applying DCARPE's sequence-level features to
teacher-forced decoder inputs would expose future length and fragmentation.
A decoder adaptation could condition its per-query additive bias on the
observed prefix. It would constitute a new causal adaptation and would
require a matched bias-only control and separate overhead measurement.
The published work itself identifies decoder-only adaptation as open.
[Selialia et al., ACL 2026, DOI 10.18653/v1/2026.acl-long.1696](https://aclanthology.org/2026.acl-long.1696/)

## Phase VII verification (2026-12-05)

- Gigant, Peng and Quesnelle's byte-level simulation assigns the same subword
  index to consecutive bytes in a subword as an experimental positional prior.
  The coordinate intervention is closely related. CA-RoPE evaluates subword
  prediction with decoded Unicode prefix coordinates under a fixed scale.
  [Decoupling the Benefits of Subword Tokenization, §5.4](https://arxiv.org/html/2604.27263v2#S5.SS4)
- Position Interpolation uses linear index rescaling to extend context in
  pretrained models. The present global control uses a training-fitted constant
  in the from-scratch comparison. [Position Interpolation](https://arxiv.org/abs/2306.15595)
- SpaceByte compares byte and subword modeling with compute controls. Compute
  Optimal Tokenization varies average bytes per token and examines scaling across
  compression rates. These studies establish prior art on controlling efficiency
  and granularity. The present experiments hold model size and vocabulary size
  fixed while varying position coordinates. [SpaceByte](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e1f418450107c4a0ddc16d008d131573-Abstract-Conference.html) · [Compute Optimal Tokenization](https://arxiv.org/abs/2605.01188v3)

The manuscript treats CA-RoPE as the experimental name for a coordinate choice.
The contribution is the controlled cross-domain comparison, calibration audit
and regime-specific replication.

