# Requirements Traceability

| Directive area | Current artifact | Status |
|---|---|---|
| Configurable D: artifact paths | `src/rope_research/paths.py` | Implemented |
| Five-domain bounded corpus | `data/synthetic.py` | Smoke implementation |
| Parquet, SHA-256, UTF-8 accounting | `data/synthetic.py` | Implemented |
| Bounded hash-verified download/cache | `data/download.py` | Implemented |
| Exact/normalized duplicate and split checks | `data/integrity.py` | Implemented |
| BPE, WordPiece, Unigram | `tokenization/train.py` | Smoke implementation |
| Reconstruction and normalized metrics | `tokenization/metrics.py` | Implemented |
| Distortion mathematics | `mathematics/distortion.py` | Implemented |
| Standard/CA/global RoPE primitives | `positional_encoding/rotary.py` | Implemented |
| Decoder-only model/training/checkpointing | — | Not started (Phase III) |
| 60k benchmark | — | Not started; small benchmark first |
| Full corpus and experimental matrix | — | Blocked by pilots and license audit |
| Manuscript results | — | Prohibited until experiments complete |

