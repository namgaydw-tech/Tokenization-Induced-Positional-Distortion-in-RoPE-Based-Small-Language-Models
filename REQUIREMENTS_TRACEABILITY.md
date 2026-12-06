# Requirements Traceability

| Directive area | Current artifact | Status |
|---|---|---|
| Configurable D: artifact paths | `src/rope_research/paths.py` | Implemented |
| Five-domain bounded corpus | `data/synthetic.py`, `scripts/audit_foundation.py` | Rebuilt 1 MiB smoke corpus and verified logical equality |
| Parquet, SHA-256, UTF-8 accounting | `data/synthetic.py` | Implemented |
| Bounded hash-verified download/cache | `data/download.py` | Implemented |
| Exact/normalized duplicate and split checks | `data/integrity.py` | Implemented |
| BPE, WordPiece, Unigram | `tokenization/train.py`, `tokenization/sweep.py` | Intrinsic vocabulary sweep and separate reversible WordPiece audit |
| Reconstruction and normalized metrics | `tokenization/metrics.py` | Implemented |
| Distortion mathematics | `mathematics/distortion.py` | Implemented |
| Standard/CA/global RoPE primitives | `positional_encoding/rotary.py` | Implemented |
| Decoder-only model/training/checkpointing | `model.py`, `pilot.py` | Implemented |
| 6k benchmark and scalable generation | `benchmark.py` | Pilot generated and aligned |
| External ingestion and integrity | `data/external.py` | Source and split limits in phase report |
| WordPiece reversible variant and coverage policy | `tokenization/prefix.py`, `audit.py` | Implemented and measured |
| External corpus scale and model matrices | `data/external.py`, Phase VII ledgers | Bounded external pilot and pilot-scale model matrices verified. Larger corpus targets remain open. |
| Manuscript results | `paper/main.tex` | Phase VII research draft |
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

## Phase VII

| Requirement | Evidence |
|---|---|
| Preserve original exposure checkpoints and evaluations | [Re-audited checkpoint ledger](manifests/phase7/exposure-verified-runs.csv) |
| Match the E01 compute cap and validate executed batch dimensions | [Compute budget and shape replay](manifests/phase7/compute-shapes.csv) |
| Compare the two regimes by training seed | [Paired measurements](manifests/phase7/regime-paired-seeds.csv) |
| Register independent seed replication before initiating training | [Fixed estimand and stopping rule](configs/experiments/phase7-replication-plan.md) · [Activation record](manifests/phase7/replication-registration.json) |
| Audit calibration, local fragmentation and held-domain sensitivity | [Calibration measurements](manifests/phase7/calibration-by-domain.csv) · [Held-domain fits](manifests/phase7/geometry-held-domain.csv) |
| Audit venue, licensing and evidence boundaries | [IICIT-2027 requirements](reports/PHASE7_VENUE.md) · [Model and dataset cards](reports/PHASE7_CARDS.md) |
| Test the prospectively registered contrasts | [Seed estimates](manifests/phase7/replication-seed-effects.csv) · [Exact tests and uncertainty](manifests/phase7/replication-primary.json) |
| Validate log-system sensitivity and bounded follow-ups | [Log BPB](manifests/phase7/log-sensitivity.csv) · [Retrieval inference audit](manifests/phase7/retrieval-prediction-audit.csv) · [Context-length measurements](manifests/phase7/context-ablation.csv) |
| Verify publication exports and update research manuscript | [Figure and measurement catalog](manifests/phase7/figure-catalog.csv) · [LaTeX source](paper/main.tex) |
## Supplementary scalability validation

| Requirement | Evidence |
|---|---|
| Corpus quotas, source provenance and isolated splits | [Acquisition manifest](manifests/scalability/corpus-manifest.json) and [independent integrity audit](manifests/scalability/corpus-audit.json) |
| 20 fits on a common larger training partition and four fresh re-fits | [Tokenizer measurement manifest](manifests/scalability/tokenizer-measurements.json) |
| Vocabulary, corpus scale, calibration, domain, fragmentation and distance | [Supplementary results](reports/SCALABILITY_VALIDATION.md) |
| Verified supplementary figures and original confirmatory protocol | [Scalability manuscript](paper/scalability_supplement.tex) and [figure manifest](manifests/scalability/figure-manifest.json) |
