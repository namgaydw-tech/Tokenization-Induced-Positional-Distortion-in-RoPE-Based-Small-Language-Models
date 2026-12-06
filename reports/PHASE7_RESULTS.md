# Phase VII scientific validation

## Audited completion

| Regime | Bundles | Raw bytes | Optimizer updates | Optimizer min | Queue wall min |
|---|---:|---:|---:|---:|---:|
| Exposure | 27 | 270,246,456 | 169,794 | 81.04 | Unobserved |
| Compute | 27 | 262,641,801 | 165,624 | 84.20 | 186.66 |
| Independent | 45 | 450,491,589 | 284,523 | 132.62 | 330.66 |

| Bounded series | Runs | Optimizer min | Observed wall min |
|---|---:|---:|---:|
| logs | 3 | 2.99 | 4.53 |
| retrieval | 6 | 1.33 | 1.96 |
| context | 9 | 2.75 | 7.87 |

Compute queue wall time sums the observed queue segments and excludes a 769.46-minute gap between the original stop and recovery.

Queue wall time includes evaluation and startup. The original resumed queue's optimizer history is complete, but one pre-restart wall segment is unavailable.

## Byte-weighted comparisons

Negative CA-minus-control BPB favours CA-RoPE. The original and compute-matched three-seed comparisons are directional evidence. The padded-shape FLOP cap includes dense parameter and attention terms and excludes optimizer arithmetic. It was replayed against the next excluded update for every run.

| Tokenizer | Comparator | Exposure delta | Compute delta | Compute − exposure delta |
|---|---|---:|---:|---:|
| bpe | rescaled | -0.0112 | -0.0162 | -0.0050 |
| bpe | standard | -0.0164 | -0.0130 | +0.0034 |
| unigram | rescaled | -0.0159 | -0.0191 | -0.0032 |
| unigram | standard | -0.0184 | -0.0141 | +0.0043 |
| wordpiece_reversible | rescaled | -0.0197 | -0.0162 | +0.0034 |
| wordpiece_reversible | standard | -0.0221 | -0.0169 | +0.0053 |

## Independent replication

| Comparator | Mean delta | Seed SD | Nominal 95% t interval | Exact lower p | Fixed-sequence p |
|---|---:|---:|---|---:|---:|
| rescaled | -0.0217 | 0.0039 | [-0.0266, -0.0168] | 0.03125 | 0.03125 |
| standard | -0.0206 | 0.0035 | [-0.0248, -0.0163] | 0.03125 | 0.03125 |

The confirmatory tests treat each training seed as one paired block and average the three tokenizer-specific effects inside the block. Five paired blocks give limited exact-test resolution. The eight-seed summary is descriptive.

## Per-domain CA-minus-standard BPB

| Regime | Natural | Code | Science | Logs | Math |
|---|---:|---:|---:|---:|---:|
| Exposure | -0.0100 | -0.0099 | -0.0085 | -0.3204 | -0.0201 |
| Compute | -0.0064 | -0.0095 | -0.0061 | -0.2237 | -0.0160 |
| Independent | -0.0104 | -0.0162 | -0.0093 | -0.2641 | -0.0150 |

## Log-system sensitivity

HDFS validation and test hold out event templates and sessions. Linux and OpenSSH remain distinct source-system evaluations. The log-only BPE follow-up uses one seed and a fresh tokenizer. HDFS timestamps and IP addresses are absent from the approved artifact. The study jointly changes source, field availability and templates.

| Split | Standard BPB | CA BPB | Rescaled BPB | CA change vs. standard |
|---|---:|---:|---:|---:|
| validation | 7.7459 | 6.5098 | 7.7374 | -15.96% |
| test | 5.3107 | 4.1012 | 5.3104 | -22.78% |
| cross_linux | 12.4121 | 9.9222 | 12.5420 | -20.06% |
| cross_openssh | 11.7422 | 9.3698 | 11.8421 | -20.20% |

## Short retrieval positive control

The practice-validation gate is 80% candidate accuracy. Chance and majority choice are both 25%. A prompt-reading oracle recovers every answer. One-token candidates eliminate candidate token-count variation. Greedy match requires the answer followed by EOS. These results apply to short prompts with the controlled fact grammar.

| Mode | Objective | Candidate | Greedy + EOS | Gate |
|---|---|---:|---:|---|
| standard | answer | 73.44% | 73.70% | Below gate |
| standard | full | 54.69% | 54.69% | Below gate |
| character | answer | 49.48% | 49.48% | Below gate |
| character | full | 57.55% | 57.81% | Below gate |
| rescaled | answer | 50.52% | 50.78% | Below gate |
| rescaled | full | 54.95% | 53.12% | Below gate |

Checkpoint replay reproduced each registered prediction metric. Counting every maximum-logit tie in favour of the correct answer put the best candidate accuracy at 73.70%. EOS followed the teacher-forced gold answer in at least 100.00% of each condition.

## Bounded context ablation

| Token cap | Mode | Validation BPB | Mean prior code-point span | Peak MiB | Tokens/s |
|---:|---|---:|---:|---:|---:|
| 128 | standard | 3.0815 | 261.8 | 211.7 | 12798 |
| 128 | character | 3.0988 | 261.8 | 211.7 | 13104 |
| 128 | rescaled | 3.0775 | 261.8 | 211.7 | 13039 |
| 256 | standard | 3.1173 | 463.1 | 335.5 | 16011 |
| 256 | character | 3.1355 | 463.1 | 335.5 | 16451 |
| 256 | rescaled | 3.1145 | 463.1 | 335.5 | 16437 |
| 512 | standard | 3.1524 | 841.8 | 580.8 | 17714 |
| 512 | character | 3.1705 | 841.8 | 580.8 | 17653 |
| 512 | rescaled | 3.1536 | 841.8 | 580.8 | 17448 |

## Local fragmentation and held-domain prediction

Negative change in held-domain MSE favours adding the local residual to the global mismatch predictor. This is an exploratory association across five domains. The training-seed SD captures some model variation and does not quantify corpus transfer.

| Regime | Coordinates | Code excluded | MSE change | Training-seed SD |
|---|---|---|---:|---:|
| exposure | absolute | False | -1.49 | 0.507 |
| exposure | absolute | True | +0.00388 | 0.00281 |
| exposure | per_codepoint | False | +0.00303 | 0.00078 |
| exposure | per_codepoint | True | +0.00671 | 0.00494 |
| compute | absolute | False | -0.73 | 0.101 |
| compute | absolute | True | +0.00163 | 0.000237 |
| compute | per_codepoint | False | +0.00177 | 0.00131 |
| compute | per_codepoint | True | +0.00334 | 0.00317 |

## Limits

Code contributes 52.15% of primary test bytes. Macro and no-code measures change the domain weights and accompany the primary analysis. The FLOP cap is a proxy and small sequential timing effects are specific to this machine. Absolute position agreement does not measure semantic similarity. Neither the core matrices nor the positive control establish transfer to long-distance retrieval.
