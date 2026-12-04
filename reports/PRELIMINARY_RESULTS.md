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

