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
| Decoder-only model/training/checkpointing | `model.py`, `pilot.py` | Implemented |
| 6k benchmark and scalable generation | `benchmark.py` | Pilot generated and aligned |
| External ingestion and integrity | `data/external.py` | Source and split limits in phase report |
| WordPiece reversible variant and coverage policy | `tokenization/prefix.py`, `audit.py` | Implemented and measured |
| Full corpus and experimental matrix | `data/external.py` scale gate | Pending split remediation and Phase V |
| Manuscript results | — | Prohibited until experiments complete |

