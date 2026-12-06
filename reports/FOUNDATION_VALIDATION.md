# Bounded research foundation validation

This pass continued from the verified Phase VII branch. It rebuilt the
foundation smoke corpus, audited the existing pilot corpus and benchmark,
and measured vocabulary-size sensitivity independently of language-model
training. The cached corpora and primary experiment identities were preserved.

## Corpus and benchmark

| Source used in the frozen pilot | Domain | Verified UTF-8 bytes |
|---|---|---:|
| FineWeb-Edu | Natural language | 3,001,382 |
| NumPy, pandas and CPython | Programming | 2,511,221 |
| PLOS abstracts | Science | 2,001,715 |
| Loghub HDFS, Linux and OpenSSH | Logs | 1,500,051 |
| GSM8K | Mathematics | 1,000,307 |
| **Pilot total** | | **10,014,676** |

The pilot contains 33,064 documents, including 31,118 training documents
and 7,201,822 training bytes. Its compressed Parquet occupies 4,717,150
bytes. The audit verified content hashes, UTF-8 byte counts, source-group
isolation, and zero normalized exact cross-split groups. The distinct
6,000-prompt benchmark contains 1,082,000 prompt bytes and zero normalized
exact prompt matches to the pilot. This does not rule out partial or
semantic overlap.

The regenerated smoke corpus contains 5,026 documents and 1,049,219 raw
bytes across five domains. Its logical table matches the historical
artifact. Physical hashes differ across Parquet writers 24.0.0 and 26.0.1.
The external corpus and generated benchmark match their frozen hashes.
[Verified inputs](../manifests/foundation/corpus-audit.json)

FineWeb-Edu carries ODC-By v1.0 and Common Crawl terms. The pinned code
repositories use BSD-3-Clause or PSF-2.0, the PLOS source supplies open
access abstracts with DOI-level provenance, and GSM8K has an MIT license.
Redacted Loghub material is retained locally under the source's research
terms. [Dataset card](PHASE7_CARDS.md) · [FineWeb-Edu card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · [PLOS data mining](https://api.plos.org/text-and-data-mining.html) · [GSM8K license](https://github.com/openai/grade-school-math/blob/master/LICENSE) · [Loghub terms](https://github.com/logpai/loghub#-license)

## Vocabulary sweep

All 20 fits reached their requested sizes and share one training-document
fingerprint. Each configuration was measured on 1,089 validation
documents. BPE, reversible WordPiece and Unigram shared 1,087 losslessly
reconstructed and aligned documents across all five sizes. That set
includes 736 log documents and 11 code files, so the pooled means weight
those domains unevenly. The geometry audit uses first-intersecting token
indices, separate training-only code-point and byte scales, and a uniform
mean over 32 rotary frequencies.

| Requested vocabulary | BPE phase | Reversible WordPiece phase | Unigram phase |
|---:|---:|---:|---:|
| 1,024 | 0.2130 | 0.1711 | 0.1501 |
| 8,192 | 0.1961 | 0.1969 | 0.2781 |
| 16,384 | 0.2036 | 0.2057 | 0.2738 |

The table uses the code-point reference. Unigram had the lowest pooled
mean at 1,024 and the highest at 8,192. Canonical WordPiece retained its
continuation-marker convention with the shared byte-level decoder.
Its exact reconstruction count was 0/1,089 at 8,192 and 8/1,089 at 16,384.
At 8,192, BPE used 7,360 items in validation, reversible WordPiece 7,216,
and Unigram 6,656, excluding the unknown marker. These findings describe
the measured tokenizer configurations and reference scales.
[Measurements and SHA-256 identities](../manifests/foundation/vocabulary-sweep.json)

## Verification and limits

| Status | Check | Observed evidence |
|---|---|---|
| PASS | CUDA and mixed precision | Python 3.13.11, PyTorch 2.10.0+cu128, CUDA runtime 12.8, driver 616.87. FP16 and BF16 optimizer probes passed. |
| PASS | Storage and GPU probe | RTX 4050 Laptop GPU with 6,141 MiB dedicated VRAM. The 512-token forward/backward probe reserved 142,606,336 bytes. C: and D: had 29.85 GB and 151.90 GB free at inspection. |
| PASS | CPU verification | 41 tests passed. Ruff and package dependency checks passed. |
| WARNING | Tokenizer refit repeatability | BPE reproduced its serialized artifact in both smoke fits. Canonical and reversible WordPiece reproduced segmentation and offsets on all 540 validation texts but changed token IDs. Unigram reproduced segmentation and offsets on 539/540. |
| WARNING | Dataset and calibration coverage | The external pilot contains Python only for programming. Log source systems differ by split. Domain balance and validation interval counts constrain the sweep interpretation. |
| BLOCKED | Exact independent refits with the current trainer settings | The WordPiece and Unigram smoke refits did not reproduce the same serialized artifacts. The completed sweep supports exact reanalysis from its hash-verified saved fits. |

[Tokenizer repeatability evidence](../manifests/foundation/tokenizer-repeatability.json)

The closest verified prior work includes DCARPE's fragmentation-conditioned
relative bias and byte-level experiments that apply shared subword
coordinates to bytes. These support framing the contribution around
controlled cross-domain evaluation. [DCARPE](https://aclanthology.org/2026.acl-long.1696/) · [Byte-level positional-prior ablation](https://arxiv.org/html/2604.27263v2#S5.SS4) · [Novelty audit](LITERATURE_AND_NOVELTY.md)

## Reproduction

From the repository root in PowerShell, using the existing CUDA environment:

```powershell
$py = 'D:/RoPE_Research/venvs/phase234/Scripts/python.exe'
$root = 'D:/RoPE_Research/experiments/foundation-validation'
$env:MPLCONFIGDIR = 'D:/RoPE_Research/cache/matplotlib'
& $py -m rope_research.cli --output "$root/smoke" --seed 2027
& $py scripts/audit_foundation.py --repeatability "$root/repeatability"
$frozen = Get-Content -Raw manifests/phase234-external-corpus.json | ConvertFrom-Json
& $py -m rope_research.tokenization.sweep --sha256 $frozen.parquet_sha256
& $py -m pytest -q
```

Use a fresh repeatability directory to produce a new pair of fits. The
sweep writes coverage, aligned measurements and geometry summaries as
Parquet, with its figures in SVG, vector PDF and 300 DPI PNG. The existing
10 MB pilot is the input for this pass. The next research milestone is a
separate 100 MB acquisition pilot with source diversity and split checks
before extending benchmark size or training exposure. The 250 MB and
500 MB targets remain available through the validated-pilot gate.
