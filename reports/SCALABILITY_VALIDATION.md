# External corpus scalability and vocabulary sensitivity

The scalability corpus is a separate version from the Phase VII corpus.
The foundation branch was pushed at `345106ae69e96d95dc5dc3b215ada5c962e81264`.
A fresh audit matched all 99 core checkpoint and evaluation bundles, 18
bounded pilot checkpoints and run records, and 20 foundation tokenizer
artifacts to their recorded hashes. The frozen 6,000-prompt benchmark is
unchanged.

## Corpus acquisition and verification

| Domain | Target UTF-8 bytes | Measured UTF-8 bytes | Training bytes | Validation bytes | Test bytes |
|---|---:|---:|---:|---:|---:|
| Natural language | 30,000,000 | 30,000,995 | 24,453,646 | 2,750,068 | 2,797,281 |
| Programming | 25,000,000 | 25,032,831 | 15,665,826 | 4,862,901 | 4,504,104 |
| Scientific literature | 20,000,000 | 20,001,328 | 15,918,223 | 2,045,029 | 2,038,076 |
| System logs | 15,000,000 | 15,000,025 | 11,956,576 | 1,514,833 | 1,528,616 |
| Mathematics | 10,000,000 | 10,000,022 | 7,417,987 | 2,209,957 | 372,078 |
| **Total** | **100,000,000** | **100,035,201** | **75,412,258** | **13,382,788** | **11,240,155** |

The corpus contains 387,135 records and 60,557 split groups. Compressed
Parquet occupies 47,836,451 bytes. Python, C, C++, Java and JavaScript
appear in all three splits, with 15 repositories assigned to splits as
whole repositories. Code-language bytes range from 4,494,409 for
JavaScript to 5,195,624 for Java. The other groups are FineWeb host,
PLOS DOI, pseudonymized HDFS block session and mathematics problem
family. Logs retain allowed event phrases, time of day and a block
alias. The corpus audit found zero normalized exact duplicates and zero
normalized exact matches to frozen benchmark prompts.

Approximate duplicate detection uses sampled five-word shingles to
retrieve candidates, followed by a Jaccard threshold of 0.85. Logs use
normalized exact matching after redaction, with repeated template text
allowed across distinct sessions. The audit cannot exclude semantic
overlap or lexical cases missed by candidate retrieval.

The source manifests record the FineWeb-Edu revision, PLOS DOI and API
response hashes, repository commits and license hashes, the Loghub HDFS
archive hash, the GSM8K split hashes, and the bounded official DeepMind
Mathematics archive range. Programming samples are source-repository
holdouts. The log evidence is within HDFS, and mathematics test
coverage is smaller than its training and validation coverage.
[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · [PLOS API](https://api.plos.org/) · [Loghub terms](https://github.com/logpai/loghub#-license) · [DeepMind Mathematics](https://github.com/google-deepmind/mathematics_dataset) · [GSM8K](https://github.com/openai/grade-school-math)

## Intrinsic analysis protocol

The four tokenizer configurations share the larger training partition
and requested vocabulary sizes of 1,024, 2,048, 4,096, 8,192 and 16,384.
The large validation cohort uses up to 256 deterministically selected
documents per domain. The matched cross-corpus analysis uses pilot
validation texts after removing groups and normalized exact or detected
near matches to larger-corpus training. Geometry comparisons intersect
the aligned, losslessly reconstructed documents across BPE, reversible
WordPiece and Unigram. Canonical WordPiece geometry is an offset
diagnostic with reconstruction validity recorded separately.

Character and byte references each use training-only scales. The shared
reference pools the three lossless comparison families at each
vocabulary size. The residual per unit separates local token density
relative to a family training rate from the difference between that
rate and the reference rate. We stratify by domain, anchor fragmentation
and powers-of-two distance bins. The descriptive group bootstrap uses
paired Unigram and BPE outcomes, resampling source groups within domains.
Its intervals are conditional on the fitted tokenizers and observed
corpora.

## Vocabulary and calibration results

All 20 fits reached their requested sizes using the same 75,412,258
training bytes from 307,475 documents. The common aligned population
contains 1,078 large validation documents and 876 matched pilot
validation documents. The latter includes 736 Linux records. Its
cross-corpus estimate is sensitive to that composition even though
the validation text is fixed.

| Fit and evaluation cohort | Calibration | Unigram rank at 1,024 | Rank at 8,192 | Rank at 16,384 |
|---|---|---:|---:|---:|
| Original pilot fits, matched pilot text | Family-specific | 1 | 3 | 3 |
| Larger fits, matched pilot text | Family-specific | 3 | 3 | 2 |
| Larger fits, large validation | Family-specific | 3 | 3 | 3 |
| Larger fits, large validation | Shared | 2 | 1 | 1 |

Rank 1 indicates the lowest pooled mean phase discrepancy among the
three lossless comparison families. The original reversal did not
generalize under family-specific calibration. At vocabulary 8,192 on
large validation, Unigram's mean code-point phase was 0.3736 versus
BPE's 0.3554 with family-specific calibration. With the shared
reference it was 0.3443 versus BPE's 0.3780. Under that shared
reference, Unigram was lower than BPE in logs, natural text and
science, and higher in code and mathematics.

Fertility, the number of tokens per whitespace unit, fell between
1,024 and 8,192 in all four measured configurations. At 8,192 BPE
used 2.9454 tokens per whitespace unit and 3.1180 bytes per token.
Unigram used 3.3600 tokens per whitespace unit and 2.7333 bytes per
token. BPE, reversible WordPiece and Unigram each reconstructed
1,078 of 1,079 validation documents. Canonical WordPiece reconstructed
one document under the shared decoder.

The distance and fragmentation tables preserve conditioning on
domain, vocabulary, calibration and reference units. On the
8,192-entry BPE fit, for example, the mean family-specific character
phase rose from 0.1295 to 0.2641 for log distances of 16--31 and
32--63 code points among pairs with two intersecting tokens. The
figures and tables report local-rate and anchor-token stratifications
separately because a one-code-point anchor can overlap only one token
even when the intervening span is highly fragmented.

The 8,192-entry shared-reference Unigram-minus-BPE estimate was
−0.0559 in logs (descriptive 95% group-bootstrap interval
−0.0634 to −0.0487) and +0.0693 in code (+0.0383 to +0.0994).
The code result spans only five held-out repository groups. The
mathematics shared-reference interval included zero. These intervals
describe sampled text groups and do not quantify fresh-training
variability or imply a predictive result.

## Fresh-fit reproducibility and resource use

Each fresh 1,024-entry fit started in a separate directory with the
same full training partition, Tokenizers 0.23.3 and four Rayon threads.

| Family | Identical artifact | Same segmentation and offsets of 1,079 | Same IDs of 1,079 |
|---|---|---:|---:|
| BPE | Yes | 1,079 | 1,079 |
| Canonical WordPiece | No | 1,079 | 1 |
| Reversible WordPiece | No | 1,079 | 1 |
| Unigram | No | 1,054 | 1,034 |

Archived-fit integrity and fresh-training determinism are separate.
The 20 primary fits and four refits have individual hashes and
measured outcomes. The two corpus scales also differ in composition
and fitting parallelism. The matched comparison therefore measures
their joint change on held-out text.

The 20 primary fits and their scoring used 67.84 CPU core-minutes.
Their combined wall time was 87.82 minutes, including Modern Standby.
Four refits added 2.70 recorded wall minutes. The resumed runner took
91.69 minutes from launch to figure export. Sampled peak worker
resident memory was 2.29 GiB. This was CPU work. Acquisition archives
and resumable parts used 941.0 MB, corpus and staging files used
142.0 MB, and the tokenizer and analysis directory used 18.0 MB.

## Reproduction and artifacts

The [corpus manifest](../manifests/scalability/corpus-manifest.json),
[integrity audit](../manifests/scalability/corpus-audit.json) and
[fit manifest](../manifests/scalability/tokenizer-measurements.json)
record source and artifact hashes. The [figure manifest](../manifests/scalability/figure-manifest.json)
maps SVG, vector PDF and 300 DPI PNG outputs to the measured tables.
The [supplementary manuscript](../paper/scalability_supplement.tex)
keeps these intrinsic results separate from the confirmatory
language-model analysis.

To re-verify and regenerate figures from the completed outputs, run
`pwsh -NoProfile -File ./scripts/scalability_after_corpus.ps1` from
the repository root. It checks the frozen corpus and benchmark,
reuses verified fits, and recomputes the statistical tables and
figures. For a new acquisition, fetch the two pinned ranges with
`scripts/fetch_scalability_archives.py logs` and
`scripts/fetch_scalability_archives.py math` using the research
Python environment. Run `python -m rope_research.data.scalability`
with each domain as the action and a fresh `--staging` directory,
then run the `build` action with a fresh `--output` directory.
PLOS API responses are pinned by their captured hashes. The live
API may serve a different snapshot when reacquired.
