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
| Phase V exact canonical-sequence BPB | `phase5_data.py`, `phase5.py` | Hash-bound subsets, explicit EOS, complete targets |
| Real-data exposure, BF16 and recovery | `phase5.py` | Document-isolated windows and atomic checkpoints |
| Phase V benchmark and common-fit scoring | `phase5_eval.py` | Exact, answer-span and candidate scores |
| Exposure and FLOP comparison budgets | `phase5_queue.py` | Independent explicit regimes |
| Paired evidence and publication exports | `phase5_analysis.py` | Seed tests and template-stratified pair bootstrap |
| Calibration and anchor boundaries for actual primary tokenizers | `phase5_geometry.py` | Validation-only measurement rows, scale provenance and vector figures |
| Exposure matrix integrity and alternative BPB weighting | `phase6_audit.py` | Full-matrix inference requires 27 verified runs |
| Domain-specific calibration and anchor fragmentation | `phase6_geometry.py` | Measured descriptive audit and sensitivity figures |
| Balanced task-trained retrieval controls | `phase6_retrieval.py`, `phase6_pilots.py` | Designs verified, GPU pilot follows primary completion |
| Executed-shape compute verification | `phase6_compute.py` | E01 history reconstructed, bounded GPU follow-up gated |

