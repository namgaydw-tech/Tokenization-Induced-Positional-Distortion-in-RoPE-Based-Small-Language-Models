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

