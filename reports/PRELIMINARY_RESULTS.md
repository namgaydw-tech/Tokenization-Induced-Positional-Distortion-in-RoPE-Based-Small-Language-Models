# Preliminary Smoke Measurements

These are executed engineering measurements from a repetitive, generated
five-domain corpus. They validate the pipeline only and provide no evidence that
one tokenizer or positional encoding is scientifically superior.

## Corpus

- 5,026 documents and 1,049,219 UTF-8 bytes (target: 1 MiB).
- Domain bytes ranged from 209,760 to 209,952.
- Splits: 3,957 train, 540 validation, 529 test.
- Zero invalid UTF-8 records, exact/normalized duplicate groups, or cross-split
  leakage groups.
- Compressed Parquet: 301,887 bytes; SHA-256
  `d9ba110b8d2d215a610d06265772117527dd741f3cfdd52de42acfdb9890bc9e`.

## Tokenizers on 1,069 held-out documents

| Family | Tokens | Bytes/token | Tokens/character | Unknown rate | Reconstruction failures | Vocab utilization |
|---|---:|---:|---:|---:|---:|---:|
| BPE | 76,468 | 2.9620 | 0.3414 | 0 | 0 | 66.41% |
| WordPiece | 76,646 | 2.9551 | 0.3422 | 0 | 1,069 | 62.79% |
| Unigram | 151,544 | 1.4946 | 0.6767 | 0 | 0 | 82.03% |

The WordPiece result is a protocol failure for lossless cross-tokenizer language
model evaluation. It is retained, not repaired post hoc.

## Intrinsic positional measurements

Scale was estimated separately from training characters per training token.
Each held-out document supplied a fixed pair of interior character anchors.

| Family | Training chars/token scale | Mean absolute discrepancy | Mean phase discrepancy | Alignment failures |
|---|---:|---:|---:|---:|
| BPE | 2.8888 | 12.2501 | 0.3535 | 0 |
| WordPiece | 2.8675 | 12.4140 | 0.3557 | 0 |
| Unigram | 1.4776 | 4.5522 | 0.1942 | 0 |

These values depend strongly on the tokenizer-specific scale and generated text
distribution. They are not a fair performance ranking and do not test CA-RoPE.
Full domain measurements are in `manifests/smoke-001-measurements.json`.

## Artifact hashes

- BPE tokenizer: `09DA0A467B0A43A8AE7F07EB5720E8D8866D6CA0E3A64CB7B05594F6AD1ABA6D`
- WordPiece tokenizer: `FCDFD53699DC1DC5968D243E5968AFE44D02D92FCC0B0013A84645551B0725BE`
- Unigram tokenizer: `55BC7BE9A452AE96A620EB7DFDF94D147A71420BB73E0D71107AF97FAC5CB41D`

## Phase II–IV sensitivity audit

The original 1,069 held-out documents remained fixed. The ID-only smoke
decoder recovered all 1,069 WordPiece strings, matching BPE and Unigram on
this fixture. The historical WordPiece decoder recovered zero. In the external
math and log subset, legacy stripping can confuse literal hash runs with
continuations. The separately trained WordPiece variant uses an out-of-alphabet
marker. Its coverage and comparison subset are tracked independently.

| Training scale and distance unit | BPE mean absolute discrepancy | WordPiece | Unigram |
|---|---:|---:|---:|
| Tokenizer-specific character | 12.250 | 12.414 | 4.552 |
| Shared character | 16.186 | 16.176 | 23.528 |
| Tokenizer-specific byte | 12.260 | 12.424 | 4.061 |
| Shared byte | 15.976 | 15.968 | 23.277 |

The rank reversal occurs under both units. Separate calibration absorbs
fertility differences, which explains why Unigram's lower Phase I discrepancy
cannot be read as an advantage under a shared coordinate system. The shared
character-scale mean phase discrepancies were 0.3481, 0.3469 and 0.4142 for
BPE, WordPiece and Unigram, respectively.

The v2 retrieval benchmark contains 6,000 generated prompts, 1,000 per style,
and 3,000 matched raw-distance pairs. Every anchor pair aligned under each of
the three frozen smoke tokenizers. Each of the 3,000 paired contexts differed
in token count for each of those tokenizers. The first distractor version
produced equal token counts under Unigram, so the pilot generator was revised
before freezing v2. These are tokenizer and data checks. Retrieval accuracy
requires model evaluation on the benchmark.

SVG, 300 DPI PNG, CSV and Parquet evidence is under
`D:/RoPE_Research/experiments/phase234-audit-v2`.

## Phase IV CUDA pilots

Each variant used the same frozen Phase I BPE, generated corpus, seed 42,
100 optimizer steps, microbatch 1 and accumulation 2. The input cap was 256
tokens and complete documents remained unpadded. Each run processed 14,383
target tokens including EOS and 42,191 raw training bytes, with estimated
4.656 × 10^11 FLOPs. The model has 5,245,184 trainable parameters. Validation
is the mean of per-document token losses over the same 32 documents.

| Position mode | First → last train NLL | Validation NLL | Tokens/s | Bytes/s | Inference tokens/s | Peak allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|---:|
| Standard, resumed | 9.155 → 4.474 | 4.512 | 1,775 | 5,206 | 105.3 | 118 / 166 |
| Character-aligned | 9.156 → 4.472 | 4.502 | 2,036 | 5,973 | 103.3 | 118 / 146 |
| Globally rescaled | 9.154 → 4.472 | 4.510 | 2,089 | 6,128 | 106.2 | 118 / 146 |

The pre-clip gradient norms were finite throughout. Maximum norms were
16.651, 12.682 and 14.797 respectively. The pilots took 8.10, 7.06 and 6.89
optimizer seconds, with checkpoints of approximately 63 MB each. The
standard run resumed at step 30. Every recorded loss and pre-clip gradient
norm matched the uninterrupted CUDA control exactly. Timings vary with
startup and concurrent machine activity.

The measured range gives a first estimate of **122–144 optimizer hours** for
27 runs with 100 MB of raw exposure each and one exposure pass at these rates.
The approximate work is 3.0 × 10^16 FLOPs using
`6 × parameters × tokens + 12 × layers × width × sum(length²)`. This estimate
excludes validation, checkpointing, restarts and changes in token fertility or
sequence length. The short generated documents did not exercise sustained
full-length attention. Measure 256- and 512-token batches on real data before
fixing Phase V hardware and time budgets. The pilot does not establish a
quality gain for any position mode.

## External 10 MB corpus

| Domain and source | UTF-8 bytes | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Natural language, FineWeb-Edu | 3,001,382 | 553 | 67 | 77 |
| Code, NumPy, pandas and CPython | 2,511,221 | 14 | 11 | 7 |
| Science, PLOS titles and abstracts | 2,001,715 | 651 | 70 | 69 |
| Logs, Loghub HDFS, Linux and OpenSSH | 1,500,051 | 28,386 | 736 | 503 |
| Math, GSM8K train | 1,000,307 | 1,514 | 205 | 201 |
| **Total** | **10,014,676** | **31,118** | **1,089** | **857** |

The final corpus has 33,064 documents in 3,413 groups and occupies 4,717,150
compressed Parquet bytes. Every record passed its UTF-8 byte count and
SHA-256 check. No exact content duplicates or shared split groups remained.
The HDFS expansion separately removed 55,939 normalized exact duplicates
before consolidation. Near-duplicate detection uses approximate candidate
selection followed by Jaccard verification. Contamination checking covers
known GSM8K test content and numerical problem families. Overlap with other
external evaluations remains unverified.

Code is Python from three projects, one assigned to each split. Science uses
PLOS metadata and abstract text. Its record hashes pin the retrieved revisions.
Log text retains allowlisted events, time fields where available, and
pseudonymous operational identifiers. Log splits are different systems to
preserve session and template isolation, so their distribution shifts by
design. Generated mathematics remains in the separate Phase I corpus.
The corpus manifest records the verified artifact hash.

## External tokenizer audit

BPE, WordPiece, Unigram and reversible WordPiece each reached 8,192 entries.
The trainers used the same 31,118 training documents and four special tokens.
The table aggregates the 1,946 validation and test documents.

| Tokenizer | Held-out tokens | Bytes/token | Vocabulary used | Unknown tokens | Historical exact documents |
|---|---:|---:|---:|---:|---:|
| BPE | 808,195 | 3.4804 | 7,763 | 5 | 1,943 |
| WordPiece | 824,099 | 3.4132 | 7,589 | 7 | 0 |
| Unigram | 920,808 | 3.0548 | 7,299 | 5 | 1,943 |

Stripping the historical WordPiece marker reconstructed 1,534 documents.
The separately trained reversible WordPiece configuration restored 1,943
documents, yielding a common exact subset of 1,943/1,946 with BPE and Unigram.
The three out-of-subset examples remain excluded. No cross-tokenizer BPB
was computed.

| Tokenizer | Shared-char mean absolute | Own-char mean absolute | Shared-byte mean absolute | Shared-char mean circular phase |
|---|---:|---:|---:|---:|
| BPE | 21.201 | 20.768 | 21.202 | 0.1944 |
| WordPiece | 21.613 | 21.915 | 21.663 | 0.1886 |
| Unigram | 30.809 | 23.975 | 30.996 | 0.2865 |

All 1,946 quartile pairs aligned per tokenizer. The absolute discrepancy
and mean phase statistics can order tokenizers differently because phase
discrepancy is circular. Each of the 6,000 v2 prompts also aligned under
each external tokenizer. All 3,000 pairs per tokenizer had distinct token
counts. Figures and underlying data are in
`D:/RoPE_Research/experiments/phase234-external-8192`.

## Phase V real-data feasibility

The common exact-text sets contain 31,117 train, 1,087 validation and 856
test documents. The train set has 7,198,675 bytes. Validation and test
score 1,567,673 and 1,223,330 bytes respectively for every tokenizer.
At context 256, the respective validation target counts are 447,775,
456,214 and 510,045 for BPE, reversible WordPiece and Unigram. The test
counts are 353,048, 360,630 and 402,378. EOS losses are separate.

| Context | Microbatch 1 | Microbatch 2 | Microbatch 4 | Microbatch 8 |
|---|---:|---:|---:|---:|
| 256 | 6.77 kB/s | 14.09 kB/s | 23.26 kB/s | 44.50 kB/s |
| 512 | 7.82 kB/s | 16.02 kB/s | 29.20 kB/s | 48.65 kB/s |

Each sweep point consumed 289,644 raw bytes and 78,508 targets. The cap
of 256,000 bytes retains the complete final document. The eight
configurations peaked at 581 MiB allocated, 920 MiB reserved and 38°C
sampled. The numbers are optimizer throughput across the complete sweep
window and exclude tokenization, checkpoint and evaluation time.

| BPE position mode | First to last train NLL | Validation BPB | Tokens/s | Bytes/s |
|---|---:|---:|---:|---:|
| Standard | 9.056 to 2.625 | 3.1173 | 12,724 | 45,155 |
| Character-aligned | 9.058 to 2.613 | 3.1355 | 12,847 | 45,593 |
| Globally rescaled | 9.057 to 2.622 | 3.1145 | 13,406 | 47,576 |

The 635-update pilots each processed 1,000,020 raw bytes and 281,786
targets, with 389,599 padding slots and 22,010 repeated context inputs.
Document-level target truncation was zero. The padded-shape estimate was
2.368 × 10^13 FLOPs per run. The standard run resumed at update 25.
All 635 losses and gradient norms and all model tensors matched the
uninterrupted control exactly. Peak allocation was 338 MiB and
maximum reservation 408 MiB. Sampled GPU utilization peaked at 55%.

At the observed 45.2–47.6 kB/s, 27 runs at 10 MB each project to
about 1.58–1.66 optimizer hours before evaluation, checkpointing and
tokenizer-specific variation. The exposure target requires approximately
1.39 effective passes through the exact training split. The separate
CPU compute-budget check stopped after five complete updates, at
39,990,214,656 estimated FLOPs against a 100 billion cap. The next
whole update would exceed the cap.

All 6,000 benchmark prompts and candidate answers fit all three tokenizers.
The standard BPE feasibility checkpoint yielded 3.1043 test BPB,
0 of 6,000 exact retrieval matches and 1,505 of 6,000 correct choices
in four-way candidate scoring (25.08%). These single-checkpoint
figures are feasibility evidence. The separate practice generator
produced 1,000 training and 100 validation examples with distinct
template families and zero frozen prompt hash overlap. Task-trained
results belong in a separate analysis.

Measured inputs and run hashes are in `manifests/phase5-pilot.json`.
Vector PDF, SVG, 300 DPI PNG and CSV plots are under
`D:/RoPE_Research/experiments/phase5/figures`.

### Phase V geometry on the primary tokenizer configurations

The frozen validation audit ran two anchor policies and four reference
calibrations across BPE, reversible WordPiece and Unigram. All 26,088
rows aligned. Decoded-prefix character starts and tokenizer raw endpoint
offsets agreed at the selected token anchors in this subset.

| Tokenizer | Shared character | Own character | Shared byte | Own byte |
|---|---:|---:|---:|---:|
| BPE | 17.9465 | 17.8052 | 17.8959 | 17.8678 |
| Reversible WordPiece | 17.8416 | 18.5053 | 17.8778 | 18.5717 |
| Unigram | 28.9666 | 21.1250 | 29.1381 | 21.2228 |

The table gives mean absolute discrepancy for quartile anchors. The
decomposition check passed throughout. With shared calibration Unigram's
mean absolute discrepancy was highest for both reference units. Logs
showed the highest whitespace-unit fertility for all three families,
ranging from 4.52 BPE tokens to 5.11 Unigram tokens per unit.
The audit measures coordinate agreement and segmentation properties.
Plots and rows are in `D:/RoPE_Research/experiments/phase5/geometry`.

### First primary checkpoint

E01 at seed 42 completed all 6,192 optimizer updates with 10,001,466 raw
bytes, 2,791,321 targets including EOS, and 42,519 document exposures.
The plan repeats 11,402 documents and covers 1.389 train-split equivalents
by bytes. It used 3,784,236 padding slots and 217,403 carried context inputs.
Training throughput was 47,997 bytes/s and 13,395 tokens/s over 208.38
optimizer seconds, with 253.46 seconds for the training loop including
telemetry and checkpoint writes. Peak GPU allocation and reservation were
336 and 384 MiB. Sampled temperature reached 38°C and sampled GPU utilization
61%. The checkpoint occupies 64,247,289 bytes. Estimated training compute
was 2.321 × 10^14 FLOPs.

Validation and test BPB were 2.4606 and 2.5141. The checkpoint had zero
exact and answer-span matches, with 1,519 correct four-way choices among
6,000 common-fit prompts (25.32%). This is one standard-RoPE seed.
The matched positional comparisons and model-training uncertainty depend
on the queued runs. See `manifests/phase5-primary-E01-s42.json`.

## Phase VI preparation snapshot (2026-12-05)

Code is 52.15% of the frozen test bytes. In E01-s42, byte-weighted,
domain-macro and no-code BPB were 2.5141, 2.7163 and 2.2483. Its domain BPBs
were 2.7581 code, 4.6541 logs, 2.0353 math, 2.3254 natural and 1.8088
science. Log evaluation crosses systems from HDFS training to Linux
validation and OpenSSH test. Group isolation comes with a source shift
that prevents attributing the elevated log BPB to position encoding alone.

The calibration-dependent winner changed in four of five external
validation domains and three of five generated-text domains. There was
no single tokenizer order across domains. The geometry outputs distinguish
the algebraic local-rate residual from the descriptive word-anchor
fragmentation proxy. Adding word-anchor fragmentation after log-distance
raised in-sample explained variance by 0.583 for BPE and 0.213 for reversible
WordPiece in the log-validation domain. These are descriptive fits to
absolute residuals after removing global calibration mismatch. Other
domain/tokenizer combinations were smaller in this audit, and the
code-validation group had only eleven documents.

The balanced retrieval design covers all 6,000 prompts. The fixed-slot
baseline scored 25.00%, seeded random choice 25.18%, and the unique literal
mention baseline 100%. Answers are recoverable at the recorded spans.
Candidate bytes are matched within each probe. Token counts can differ,
so the follow-up reports both raw summed and token-normalized likelihood.

E01's shape replay verified all 6,192 updates and 232,092,325,183,488
estimated training FLOPs. This is a dense padded-shape proxy. The new
bounded compute-matched and task-trained GPU pilots are gated on the
complete primary matrix.

A separate CPU practice smoke adapted a copy of E01 on 4,170 generated
bytes in three updates. On a 16-item practice-validation control check,
full-context candidate accuracy went from 4/16 to 3/16 and greedy exact
match stayed at 0/16. This verified the execution path only. It did not
select the task-training budget or evaluate the frozen test benchmark.

## Completed exposure matrix

All 27 checkpoint and evaluation bundles passed the frozen identity audit.
The matrix processed 270,246,456 training bytes in 169,794 optimizer updates.
Its saved histories contain 4,862.19 optimizer seconds (81.04 minutes). The
last-segment training timers sum to 5,769.22 seconds, excluding the
pre-restart wall segment of E04, evaluation and startup. The optimization
sum includes both saved segments of E04.

| Tokenizer | Standard mean BPB | CA mean BPB | Rescaled mean BPB | CA − standard | CA − rescaled |
|---|---:|---:|---:|---:|---:|
| BPE | 2.516 | 2.499 | 2.511 | −0.0164 | −0.0112 |
| Reversible WordPiece | 2.537 | 2.515 | 2.534 | −0.0221 | −0.0197 |
| Unigram | 2.452 | 2.433 | 2.449 | −0.0184 | −0.0159 |

Each mean uses the same three registered seeds. The exact paired
two-sided sign-flip tests give unadjusted p=0.25 for all six BPB contrasts
and Holm-adjusted p=1 within the primary family. Macro and no-code
contrasts retain the direction of the byte-weighted results. The
mean BPB gain against global rescaling was present in these runs.
Three training seeds leave substantial uncertainty about generalization.

| Domain | Standard | CA | Rescaled |
|---|---:|---:|---:|
| Code | 2.7419 | 2.7320 | 2.7385 |
| Logs | 4.8283 | 4.5079 | 4.7927 |
| Math | 2.0127 | 1.9925 | 2.0099 |
| Natural | 2.3059 | 2.2959 | 2.3044 |
| Science | 1.7903 | 1.7818 | 1.7893 |

Each domain row equally averages the nine tokenizer-by-seed observations
per position mode. Mean macro BPBs were 2.7358, 2.6620 and 2.7270 for
standard, CA and rescaled RoPE. For the no-code pooled score these
were 2.2395, 2.2105 and 2.2360. All 27 greedy exact-match rates were zero,
and four-way candidate accuracy ranged from 24.65% to 26.28%.

Mean throughput was 16.00k, 16.56k and 16.46k target tokens/s for standard,
CA and rescaled RoPE. Mean peak allocated memory was approximately 336 MiB
in each mode. These are system measurements. Sequential run timing and GPU
state can affect small differences, and a fused-kernel efficiency effect
cannot be isolated from these measurements.

## Bounded common-compute GPU pilot

| Tokenizer | Target tokens | Carried inputs | Padding | Raw bytes | Estimated TFLOPs | Optimizer seconds |
|---|---:|---:|---:|---:|---:|---:|
| BPE | 119,957 | 9,672 | 161,939 | 441,933 | 9.9714 | 7.55 |
| Reversible WordPiece | 117,813 | 9,610 | 164,817 | 430,251 | 9.9967 | 7.36 |
| Unigram | 126,715 | 10,664 | 153,389 | 410,975 | 9.9562 | 9.20 |

The shared cap was 10 TFLOPs. Reconstructed microbatch shapes matched
every logged forward-plus-backward arithmetic proxy. Equal estimated
compute produced different raw exposures. Scaling the observed pilot
rates to the E01 exposure-run work estimate projects about 84.1 optimizer
minutes for 27 compute-matched runs. This estimate excludes evaluation,
startup and checkpoint writes and assumes throughput scales linearly.

## Controlled task-trained retrieval pilot

Practice validation selected 199,140 bytes. The two budgets averaged
70/300 and 71/300 correct choices across the three BPE modes. The selected
budget used the same ordered raw exposure for each mode. The 100 validation
records are from a separate template family from practice training and the
frozen benchmark. The pretrained checkpoint hashes remained unchanged.

| Position mode | Balanced zero-shot | Task-trained | Task-trained, token-normalized | High-fragmentation task-trained |
|---|---:|---:|---:|---:|
| Standard | 24.97% | 25.77% | 25.27% | 25.80% |
| Character-aligned | 25.45% | 25.57% | 24.95% | 25.13% |
| Globally rescaled | 25.58% | 26.13% | 25.37% | 25.53% |

These candidate scores each cover 6,000 prompts. Every greedy exact-match
score was zero. All task-trained original-answer scores under the
no-context or shuffled-fact controls ranged from 24.68% to 25.10%.
On intact prompts, per-token normalization brought all three task-trained
models within 0.37 percentage points of chance. The higher-fragmentation
variant reduced candidate accuracy for CA and rescaled RoPE after practice,
while the standard model had similar scores in both variants. This
single-seed BPE pilot does not establish robust retrieval transfer or
a CA-specific improvement. The full task-trained matrix was deferred.

The manifests preserve the validation-only selection, compute pilot and
six control evaluation hashes. The local pilot outputs include learning
curves, fragmentation-conditioned tables and the underlying control Parquet
rows. The full compute-matched queue remains a separate opt-in experiment.

## Phase VII compute-matched comparison

All 27 compute-matched runs passed the artifact and padded-shape replay audits. Mean character-aligned minus standard RoPE test BPB ranged from −0.0169 to −0.0130 across tokenizer families. Against global rescaling it ranged from −0.0191 to −0.0162. The three-seed exact probabilities remained 0.25 before and 1.00 after Holm adjustment. [Detailed results and domain sensitivity](PHASE7_COMPUTE.md)

The separate, prospective five-seed exposure replication reduced mean BPB by 0.0217 versus global rescaling and 0.0206 versus standard RoPE. Both fixed-sequence one-sided exact tests gave 0.03125. The HDFS follow-up retained the directional log difference at one seed. All six retrieval positive controls fell below the 80% practice-validation gate. CA-RoPE increased validation BPB in the one-seed, 1-million-byte BPE context ablation at all three caps. [Complete Phase VII results](PHASE7_RESULTS.md)
