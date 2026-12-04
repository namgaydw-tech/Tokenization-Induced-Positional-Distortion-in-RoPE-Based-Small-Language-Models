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

