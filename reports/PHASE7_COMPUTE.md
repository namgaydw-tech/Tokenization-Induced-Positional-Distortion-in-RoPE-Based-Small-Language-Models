# Exposure- and compute-matched comparison

All 27 original exposure-matched bundles match the published checkpoint and evaluation hashes. All 27 compute-matched bundles passed the same identity and artifact checks. An independent replay confirmed each run's padded microbatch shapes, repeated context, padding and selected optimizer-update prefix. Every next excluded update would have exceeded the 232,092,325,183,488-FLOP cap. The dense padded-shape proxy excludes optimizer arithmetic and does not measure executed hardware FLOPs.

| Regime | Raw training bytes | Updates | Optimizer minutes | Observed queue wall minutes |
|---|---:|---:|---:|---:|
| Original exposure | 270,246,456 | 169,794 | 81.04 | Incomplete timing record |
| Compute | 262,641,801 | 165,624 | 84.20 | 186.66 |

The compute wall time sums two active queue segments. It includes startup, evaluation and standby inside each segment. It excludes the offline gap between the Windows session shutdown and checkpoint recovery. The original exposure wall record lacks a pre-restart segment.

## Paired held-out BPB

Negative values favour CA-RoPE. Each cell averages three paired training seeds. All six comparisons had two-sided exact (p=0.25) and Holm-adjusted (p=1) in each regime.

| Tokenizer | Comparator | Exposure delta | Compute delta |
|---|---|---:|---:|
| BPE | Standard | −0.0164 | −0.0130 |
| BPE | Rescaled | −0.0112 | −0.0162 |
| Reversible WordPiece | Standard | −0.0221 | −0.0169 |
| Reversible WordPiece | Rescaled | −0.0197 | −0.0162 |
| Unigram | Standard | −0.0184 | −0.0141 |
| Unigram | Rescaled | −0.0159 | −0.0191 |

| Test weighting or domain | Exposure vs. standard | Compute vs. standard | Exposure vs. rescaled | Compute vs. rescaled |
|---|---:|---:|---:|---:|
| Byte-weighted | −0.0190 | −0.0147 | −0.0156 | −0.0172 |
| Domain macro | −0.0738 | −0.0523 | −0.0650 | −0.0626 |
| No-code byte-weighted | −0.0289 | −0.0203 | −0.0254 | −0.0235 |
| Natural text | −0.0100 | −0.0064 | −0.0085 | −0.0068 |
| Code | −0.0099 | −0.0095 | −0.0066 | −0.0113 |
| Science | −0.0085 | −0.0061 | −0.0075 | −0.0068 |
| Logs | −0.3204 | −0.2237 | −0.2848 | −0.2718 |
| Mathematics | −0.0202 | −0.0160 | −0.0174 | −0.0164 |

The second table averages the paired differences equally across tokenizer families. Code contributes 52.15% of test bytes. Macro and no-code results retain the observed direction. The large log contrast is subject to the HDFS/Linux/OpenSSH source shift.

Under matched proxy compute, Unigram processed 9.10–9.12 million bytes, compared with 9.97–10.08 million for the other families. All 27 compute runs produced zero greedy retrieval exact matches. Four-choice candidate accuracy spanned 24.50–26.00% on the common test prompts. Peak allocated GPU memory was 334.7–337.5 MiB and peak sampled GPU temperature was 39–52 °C. Timing reflects sequential runs on one laptop GPU.

## Positional geometry and predictive association

Under the character-coordinate calibration, the tokenizer with the lowest mean absolute discrepancy changed between shared and tokenizer-specific scales in four domains. BPE ranked first in code under both scales, but the ordering of the other two families changed. Only 11 aligned code intervals were available on the validation split under the quartile policy.

Adding the absolute local residual reduced average held-domain prediction error in both regimes. The reduction was driven by the high-leverage code fold. Without code, or after expressing the terms per code point, adding the local residual increased average prediction error. These exploratory results do not establish a general relationship between geometric alignment and BPB effects.

The [verified run ledger](../manifests/phase7/compute-verified-runs.csv) records the full evaluation and efficiency measures. The [paired seed summaries](../manifests/phase7/compute-seed-contrasts.csv) include standard deviations and nominal confidence intervals. The [geometry evidence](../manifests/phase7/geometry-held-domain.csv) records each fold and sensitivity specification.
