# MASTER RESEARCH DIRECTIVE
## Tokenization-Induced Positional Distortion in RoPE-Based Small Language Models: A Controlled Cross-Domain Empirical Study

Act as a senior AI research scientist, mathematical machine learning researcher, NLP architect, dataset engineer, GPU optimization specialist and reproducibility engineer.

Your responsibility is to implement an end-to-end, publication-oriented experimental research framework targeting the International Conference on Intelligent Computing and Interactive Technologies (IICIT-2027), IIIT Allahabad.

**Repository:**
https://github.com/namgaydw-tech/Tokenization-Induced-Positional-Distortion-in-RoPE-Based-Small-Language-Models

Do not treat this project as a conventional chatbot development task. This is a controlled empirical investigation of fundamental Transformer architecture and positional representation.

---

# 1. PRIMARY RESEARCH OBJECTIVE

Investigate how different tokenization algorithms introduce variations in relative positional geometry across heterogeneous data domains in Rotary Position Embedding (RoPE)-based Small Language Models.

Develop, mathematically characterize and experimentally evaluate a candidate positional encoding mechanism provisionally named:

**CA-RoPE — Character-Aligned Rotary Position Embedding**

Investigate whether character-aligned positional coordinates reduce sensitivity to token fragmentation while maintaining or improving language modelling, contextual retrieval and computational efficiency.

Do not assume that CA-RoPE is novel or superior. Establish its relationship to existing methods through verified literature and controlled experiments.

---

# 2. RESEARCH QUESTIONS

Investigate the following:

- RQ1: How do BPE, WordPiece and Unigram tokenization affect relative token distances across different data domains?
- RQ2: How does token fragmentation influence RoPE rotational phase variation?
- RQ3: Is positional variation associated with contextual retrieval degradation?
- RQ4: Does character-aligned RoPE improve robustness across heterogeneous domains?
- RQ5: Can improvements be distinguished from simple global position rescaling?
- RQ6: What are the computational and memory trade-offs?
- RQ7: How do vocabulary size, model capacity and context length influence the observed effects?
- RQ8: Do positional encoding effects persist under matched raw-text exposure and matched computational budgets?

Define corresponding null and alternative hypotheses before conducting final experiments.

---

# 3. HARDWARE AND ENVIRONMENT CONSTRAINTS

Available hardware:

- NVIDIA GeForce RTX 4050 Laptop GPU
- 6 GB dedicated GPU VRAM
- Windows development environment
- CUDA-enabled PyTorch
- Limited C: drive storage
- D: drive available for datasets, checkpoints, caches and experimental artifacts

Requirements:

- Automatically detect Python, CUDA, PyTorch and GPU compatibility.
- Do not assume the installed CUDA driver version matches the PyTorch runtime.
- Implement mixed-precision training with hardware compatibility checks.
- Support gradient accumulation and configurable microbatch sizes.
- Implement gradient checkpointing where beneficial.
- Provide CPU-compatible unit tests.
- Implement checkpoint recovery and automatic training resumption.
- Monitor GPU memory, throughput and temperature where accessible.
- Avoid redundant dataset downloads.
- Store large artifacts on the D: drive.
- Do not install unnecessary system-level dependencies.
- Provide PowerShell-compatible execution commands.

Recommended artifact locations:

- D:/RoPE_Research/datasets
- D:/RoPE_Research/tokenizers
- D:/RoPE_Research/checkpoints
- D:/RoPE_Research/experiments
- D:/RoPE_Research/cache

All paths must be configurable through environment variables.

---

# 4. CROSS-DOMAIN DATASET ENGINEERING

Construct a reproducible multidomain corpus containing five primary research domains.

## Domain A — Natural Language

Candidate sources:

- FineWeb-Edu
- WikiText-103
- TinyStories for smoke tests

Investigate:

- General vocabulary fragmentation
- Sentence-level positional variation
- Long-distance contextual dependencies
- Rare-word segmentation

Initial training allocation: 30 MB.

## Domain B — Programming and Software Engineering

Candidate sources:

- The Stack or The Stack v2, subject to access and licensing
- CodeSearchNet
- Permissively licensed source-code repositories

Include:

- Python
- C
- C++
- Java
- JavaScript

Investigate:

- Identifier fragmentation
- Function names
- Nested syntactic dependencies
- Bracket matching
- Indentation
- Long-distance variable retrieval
- Code completion

Initial training allocation: 25 MB.

## Domain C — Scientific and Engineering Literature

Candidate sources:

- arXiv scientific text datasets
- Scientific Papers dataset
- Appropriately licensed open-access scientific literature

Include:

- Artificial intelligence
- Computer science
- Engineering
- Physics
- Biology
- Medical and scientific terminology

Investigate:

- Specialized vocabulary
- Scientific notation
- Rare technical terms
- Abbreviations
- Mathematical references
- Long technical expressions

Initial training allocation: 20 MB.

## Domain D — Cybersecurity and System Logs

Candidate sources:

- Loghub
- HDFS logs
- BGL logs
- Linux system logs
- OpenSSH logs
- Additional appropriately licensed public event-log datasets

Investigate:

- IP addresses
- Timestamps
- Hexadecimal identifiers
- Event identifiers
- Authentication events
- Structured log templates
- Long-distance event correlation
- Session identifier retrieval

Do not include private credentials, personal information or proprietary operational logs.

Initial training allocation: 15 MB.

## Domain E — Mathematics and Symbolic Reasoning

Candidate sources:

- GSM8K training split
- DeepMind Mathematics Dataset
- Appropriately licensed mathematical datasets
- Procedurally generated mathematical expressions

Investigate:

- Digit fragmentation
- Decimal numbers
- Scientific notation
- Mathematical operators
- Nested expressions
- Variable binding
- Symbolic dependencies
- Equation completion

Initial training allocation: 10 MB.

## Dataset requirements

Initial corpus target: approximately 100 MB of UTF-8 raw text.

Implement configurable corpus scales:

- 1 MB smoke-test corpus
- 10 MB pilot corpus
- 100 MB primary corpus
- 250 MB extended corpus
- 500 MB optional scalability corpus

Do not automatically download the full upstream datasets when bounded streaming or sampling is available.

Implement:

- Source provenance
- License verification
- Dataset revision pinning
- Exact and near-duplicate detection
- Document-level splitting
- Repository-level splitting for source code
- Template or session-level splitting for logs
- Problem-family splitting for synthetic mathematics
- Train, validation and test isolation
- Domain-balanced sampling
- Unicode validation
- UTF-8 byte accounting
- SHA-256 integrity verification
- Dataset statistics and manifests

Prevent contamination between pretraining corpora and external evaluation benchmarks wherever feasible. Document any overlap that cannot be ruled out.

Preserve domain-relevant whitespace, indentation, punctuation, case and mathematical symbols.

Store data using Apache Parquet with efficient compression.

Create a dataset card documenting sources, licensing, limitations and preprocessing.

---

# 5. ORIGINAL RESEARCH BENCHMARK

Develop a custom benchmark provisionally named:

**RoPE-PosDist-Bench**

Rotary Positional Distortion Benchmark.

Target approximately 60,000 benchmark records, subject to validation and feasibility:

- Natural language: 10,000
- Programming: 10,000
- Scientific text: 10,000
- Cybersecurity logs: 10,000
- Mathematical expressions: 10,000
- Controlled synthetic positional stress tests: 10,000

Implement a smaller benchmark before scaling to the full target.

Each record should contain, where applicable:

- Sample ID
- Domain
- Source and source revision
- Raw text
- Character count
- UTF-8 byte count
- Anchor spans
- Anchor start and end offsets
- Character distance
- Byte distance
- Tokenizer identifier
- Token IDs
- Token offsets
- Token distance
- Fragmentation ratio
- Tokens per character
- Bytes per token
- Unknown-token rate
- Reconstruction validity
- RoPE phase discrepancy
- Context length
- Retrieval question
- Ground-truth answer
- Difficulty level
- Random seed
- Dataset split

All numerical measurements must be generated through actual executable code.

Do not populate experimental fields with invented values.

Store raw benchmark records separately from derived tokenizer and model measurements.

Design the benchmark to support publication on Hugging Face, but redistribute only data permitted by the relevant licenses.

---

# 6. TOKENIZATION ARCHITECTURE

Implement and train three tokenizer families from scratch:

1. Byte-Pair Encoding (BPE)
2. WordPiece
3. Unigram Language Model

Train all tokenizers using identical training documents and matched effective vocabulary sizes.

Primary vocabulary size: 8,192.

Vocabulary ablation configurations:

- 1,024
- 2,048
- 4,096
- 8,192
- 16,384

Implement:

- Shared or explicitly controlled normalization
- Comparable preprocessing and pretokenization
- Consistent special-token accounting
- Reversible text reconstruction where feasible
- Character and byte offset mapping
- Unknown-token handling
- Unicode compatibility
- Deterministic tokenizer training
- Tokenizer serialization
- Vocabulary utilization analysis

Explicitly document differences in native tokenizer assumptions.

Do not silently modify WordPiece or Unigram and present the resulting variants as canonical algorithms.

Where tokenizers cannot reconstruct raw text losslessly, report coverage failures. Restrict cross-tokenizer likelihood comparisons to a transparently defined lossless evaluation protocol or common valid subset.

Include special tests for:

- Long compound identifiers
- Medical terminology
- Scientific expressions
- Numerical strings
- IP addresses
- UUIDs
- Mathematical operators
- Whitespace and indentation
- Unicode symbols

Compare tokenization behaviour independently of model training.

---

# 7. MATHEMATICAL RESEARCH

Develop rigorous mathematical formulations for tokenization-induced positional variation.

Start with the standard RoPE frequency definition:

θᵢ = 10000^(-2i/d)

where d represents the rotary head dimension.

Define the rotary transformation:

q′ₘ = R(m, θ)qₘ

k′ₙ = R(n, θ)kₙ

Derive the relative-position identity of rotary attention.

For two aligned raw-text anchors a and b, define:

Δt = tᵦ − tₐ

Δc = cᵦ − cₐ

where t represents token indices and c represents character offsets.

Define a normalized positional reference:

Δp = Δc / s

where s is a fixed scaling factor estimated exclusively from training data.

Investigate candidate distortion measures:

- Absolute normalized positional discrepancy
- Relative positional discrepancy
- Signed positional bias
- Pairwise cross-tokenizer position variation
- Frequency-dependent phase discrepancy
- Circular angular distance
- Mean positional distortion
- Distance-conditioned distortion

For phase discrepancy, investigate:

Dᵢ = 1 − cos[(Δt − Δp)θᵢ]

Aggregate across rotary dimensions using explicitly justified weighting.

Analyze:

- Mathematical properties
- Range and interpretation
- Behaviour under increased fragmentation
- Sensitivity to anchor distance
- Sensitivity to rotary frequency
- Scaling invariance and limitations
- Character-coordinate versus byte-coordinate references

Treat raw-text coordinates as an operational reference, not an inherently correct semantic distance.

Implement a deterministic span-alignment policy for anchors that intersect multiple tokens. Report alignment failures and ambiguity rates.

Do not invent theorem proofs. Clearly distinguish definitions, mathematical derivations, conjectures and empirically supported findings.

---

# 8. POSITIONAL ENCODING IMPLEMENTATION

Implement three primary positional encoding configurations.

## Configuration P1 — Standard RoPE

Use ordinary sequential token indices.

## Configuration P2 — Character-Aligned RoPE

Use normalized raw-text character-start offsets:

pₘ = cₘ / s

Implement fractional positional coordinates without rounding unless explicitly evaluated as an ablation.

Support:

- Batched position IDs
- Padding
- Document-boundary resets
- Causal attention
- Autoregressive generation
- KV-cache compatibility
- Dynamic context lengths
- UTF-8 and Unicode offset consistency

Ensure generation uses only information available from already observed or generated tokens. Do not use future character offsets to predict the next token.

## Configuration P3 — Globally Rescaled RoPE

Implement a global token-position scaling baseline.

Select scaling factors using training or validation data only.

Use this configuration to isolate genuine character alignment effects from simple positional-frequency scaling.

## Additional ablations

- Byte-aligned RoPE
- Tokenizer-specific scaling versus shared scaling
- Token-start versus token-midpoint offsets for appropriate non-leaking evaluation
- Different RoPE theta values
- Rotary dimension variation
- Alternative positional encoding baselines where computationally feasible

Verify mathematical equivalence when character-aligned positions reduce to ordinary token positions.

Keep these positional variants modular and interchangeable.

---

# 9. SMALL LANGUAGE MODEL ARCHITECTURE

Implement a decoder-only Transformer from scratch using PyTorch.

## Model A — Approximately 5.25M parameters

- Transformer blocks: 4
- Hidden dimension: 256
- Attention heads: 4
- Head dimension: 64
- Feed-forward dimension: 1,024
- Vocabulary: 8,192
- RMSNorm
- GELU
- Causal self-attention
- Tied input and output embeddings
- Configurable RoPE implementation
- Training context: 256 or 512 tokens

Calculate and verify the actual trainable parameter count.

## Model B — Approximately 15M parameters

Implement an extended configurable architecture for secondary experiments.

## Model C — Approximately 35M parameters

Implement as an optional scalability configuration.

Do not launch extended model training until the primary model has been benchmarked successfully.

Implement:

- Configurable Transformer blocks
- Multi-head attention
- Attention masking
- KV caching
- Efficient attention kernels where supported
- Stable numerical operations
- Mixed precision
- AdamW optimizer
- Learning-rate scheduling
- Warmup
- Gradient clipping
- Gradient accumulation
- Checkpointing
- Training and validation logging
- Parameter-count reporting
- FLOP estimation

Use identical architecture and optimization settings across primary tokenizer and positional encoding comparisons.

---

# 10. CONTROLLED EXPERIMENTAL MATRIX

Implement the following primary experiment configurations:

| Experiment | Tokenizer | Positional encoding |
|---|---|---|
| E01 | BPE | Standard RoPE |
| E02 | WordPiece | Standard RoPE |
| E03 | Unigram | Standard RoPE |
| E04 | BPE | CA-RoPE |
| E05 | WordPiece | CA-RoPE |
| E06 | Unigram | CA-RoPE |
| E07 | BPE | Globally Rescaled RoPE |
| E08 | WordPiece | Globally Rescaled RoPE |
| E09 | Unigram | Globally Rescaled RoPE |

Use random seeds:

- 42
- 123
- 2027

Primary experimental target: 27 training runs.

Implement two independent comparison regimes.

## Regime A — Raw-text exposure matched

Match the raw training documents and total UTF-8 byte exposure.

Track resulting:

- Token counts
- Optimizer steps
- FLOPs
- Training time
- Context coverage

## Regime B — Compute matched

Match estimated training FLOPs using a documented computational budget.

Record actual raw-text exposure and processed token counts.

Do not assume equal token counts imply equal computational cost.

The complete two-regime matrix contains up to 54 training runs.

Run feasibility pilots before committing to the complete matrix.

All five domains must be evaluated independently using the trained multidomain models. Do not create five separate training matrices unless justified by a later ablation study.

---

# 11. CONTROLLED SYNTHETIC EXPERIMENTS

Develop procedural generators that isolate positional dependencies.

Include:

- Associative key-value retrieval
- Needle-in-a-haystack retrieval
- Repeated identifier retrieval
- Variable-definition retrieval
- Function-name association
- Mathematical variable binding
- Bracket and delimiter matching
- Log-event identifier correlation
- Scientific abbreviation resolution
- Fragmentation-controlled distractors
- Long-distance copying

Control:

- Raw-text distance
- Token distance
- Distractor count
- Identifier frequency
- Fragmentation severity
- Context length
- Anchor location
- Answer length
- Task difficulty

Create paired samples in which meaningful task structure remains unchanged while fragmentation patterns vary.

Separate synthetic training, validation and test templates and random seeds.

Evaluate zero-shot retrieval separately from retrieval after controlled task training.

Do not confuse failure to learn a task with failure of positional encoding.

---

# 12. EVALUATION METRICS

## Language modelling

- Bits per byte
- Negative log-likelihood
- Byte-normalized loss
- Exact text reconstruction
- Per-domain performance
- Generalization to held-out data

Do not compare token-level perplexity directly across different tokenizers as if token units were identical.

Use identical raw-text evaluation targets and explicitly document context truncation, EOS accounting and normalization.

## Positional analysis

- Mean positional discrepancy
- Median positional discrepancy
- Circular phase discrepancy
- Fragmentation-conditioned distortion
- Distance-conditioned distortion
- Cross-domain distortion variation
- Frequency-wise phase analysis

## Retrieval and reasoning

- Exact-match accuracy
- Answer-span accuracy
- Retrieval accuracy versus context length
- Retrieval accuracy versus fragmentation severity
- Variable-binding accuracy
- Identifier-copy accuracy

## Computational efficiency

- Training throughput in tokens per second
- Training throughput in bytes per second
- Peak allocated and reserved GPU memory
- Estimated training FLOPs
- Total training duration
- Inference latency
- Generation throughput
- Model checkpoint size
- Tokenizer processing latency

## Attention diagnostics

- Attention entropy
- Distance-conditioned attention
- Attention concentration around relevant spans
- Layer-wise attention analysis
- Head-wise positional behaviour

Do not treat attention visualizations alone as evidence of causal mechanisms.

---

# 13. STATISTICAL VALIDATION

Implement a rigorous statistical analysis framework.

Include:

- Mean and standard deviation across independent seeds
- Confidence intervals
- Paired bootstrap analysis over evaluation examples
- Effect-size estimation
- Appropriate paired significance tests
- Multiple-comparison correction
- Domain-wise analysis
- Fragmentation-stratified analysis
- Sensitivity analysis

Distinguish between model-training variability and evaluation-sample uncertainty.

Avoid treating individual tokens or examples as independent model-training replicates.

Predefine primary metrics and comparisons before final experiments.

Report negative, null and inconclusive results transparently.

---

# 14. VISUALIZATION AND SCIENTIFIC FIGURES

Generate publication-quality figures directly from experimental artifacts.

Required figures:

1. Complete research architecture
2. Tokenization workflow
3. Standard RoPE mathematical representation
4. Character-aligned RoPE representation
5. Cross-domain fragmentation distributions
6. Tokenizer vocabulary utilization
7. Relative positional discrepancy heatmap
8. RoPE phase discrepancy by frequency
9. Distortion versus anchor distance
10. Distortion versus fragmentation severity
11. Training and validation loss curves
12. Bits-per-byte comparisons
13. Retrieval accuracy versus context length
14. Per-domain performance comparisons
15. Attention heatmaps
16. GPU memory utilization
17. Computational efficiency comparisons
18. Ablation study results
19. Confidence interval and effect-size plots
20. Accuracy-efficiency trade-off curves

Export:

- PNG at 300 DPI or higher
- SVG
- Vector PDF
- Underlying CSV or Parquet measurement tables

Do not create fabricated publication figures.

All result figures must be traceable to experiment IDs and source artifacts.

---

# 15. LITERATURE REVIEW AND NOVELTY VERIFICATION

Conduct a structured literature review using verified academic sources.

Investigate:

- RoFormer
- Rotary Position Embedding
- Relative positional representations
- BPE
- WordPiece
- Unigram tokenization
- SentencePiece
- Tokenizer fertility
- Tokenization fragmentation
- Tokenization efficiency
- Tokenizer-free language models
- Character-level and byte-level language models
- Character-aware positional encoding
- Continuous positional representations
- Context-length extrapolation
- RoPE scaling
- Small language models
- Cross-domain language modelling
- Compute-optimal tokenization

Search established sources such as:

- arXiv
- ACL Anthology
- IEEE Xplore
- ACM Digital Library
- SpringerLink
- NeurIPS
- ICML
- ICLR
- Transactions of the Association for Computational Linguistics

Create:

- Verified BibTeX bibliography
- Related-work comparison table
- Research-gap analysis
- Novelty-risk assessment
- Literature review notes
- Citation verification report

Verify author names, titles, publication dates, DOI identifiers and URLs.

Do not fabricate citations or claim that no prior work exists without sufficient evidence.

If character-aligned rotary positioning already exists, reposition the contribution around controlled cross-domain empirical validation and benchmark development.

---

# 16. REPOSITORY ARCHITECTURE

Initialize the repository with the following modular structure:

```text
RoPE-SLM/
├── README.md
├── LICENSE
├── RESEARCH_PROTOCOL.md
├── MASTER_RESEARCH_DIRECTIVE.md
├── EXPERIMENT_REGISTRY.md
├── CHANGELOG.md
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
├── configs/
│   ├── datasets/
│   ├── tokenizers/
│   ├── models/
│   └── experiments/
├── src/
│   └── rope_research/
│       ├── data/
│       ├── tokenization/
│       ├── alignment/
│       ├── mathematics/
│       ├── models/
│       ├── positional_encoding/
│       ├── training/
│       ├── evaluation/
│       └── statistics/
├── scripts/
├── benchmarks/
├── notebooks/
├── tests/
├── experiments/
├── manifests/
├── results/
├── figures/
├── references/
├── reports/
├── hf_artifacts/
└── paper/
    ├── main.tex
    ├── sections/
    ├── tables/
    ├── figures/
    └── references.bib
```

Avoid using package names that shadow installed dependencies such as tokenizers or datasets.

Do not commit large checkpoints, datasets, credentials or system-specific caches to GitHub.

Implement GitHub Actions for CPU-based tests, formatting and linting.

---

# 17. TESTING AND VERIFICATION

Create comprehensive automated tests covering:

- Dataset integrity
- Dataset leakage
- Tokenizer determinism
- Text reconstruction
- Character and byte offsets
- Unicode processing
- Anchor-span alignment
- Standard RoPE relative-position identities
- CA-RoPE mathematical consistency
- Globally rescaled RoPE
- Causal masking
- Future-information leakage
- Position resets
- Padding
- Fractional positions
- Attention calculations
- Loss calculations
- Bits-per-byte calculations
- Autoregressive generation
- KV-cache correctness
- CPU and GPU consistency
- Checkpoint restoration
- Synthetic benchmark generation
- Statistical calculations
- Experiment reproducibility

Maintain an explicit verification report with PASS, FAIL, WARNING and BLOCKED statuses.

Do not mark an experiment as verified without executing its corresponding validation.

---

# 18. HUGGING FACE PUBLICATION

Prepare publication-compatible artifacts:

- RoPE-PosDist-Bench dataset
- Trained BPE tokenizer
- Trained WordPiece tokenizer
- Trained Unigram tokenizer
- Standard RoPE model checkpoints
- CA-RoPE model checkpoints
- Globally rescaled RoPE checkpoints
- Dataset cards
- Model cards
- Evaluation reports
- Reproduction instructions

Use Safetensors where appropriate.

Prepare upload scripts with secure environment-based authentication.

Do not expose Hugging Face tokens.

Do not publish artifacts before checking licensing, integrity and experimental validity.

---

# 19. RESEARCH MANUSCRIPT

Prepare an Overleaf-compatible LaTeX manuscript.

Use the official IICIT-2027 manuscript template after verifying the conference requirements.

Suggested structure:

1. Abstract
2. Introduction
3. Related Work
4. Mathematical Background
5. Problem Formulation
6. Proposed Character-Aligned RoPE
7. Cross-Domain Dataset Methodology
8. Experimental Architecture
9. Experimental Design
10. Results
11. Statistical Analysis
12. Ablation Studies
13. Computational Efficiency
14. Discussion
15. Limitations
16. Reproducibility Statement
17. Conclusion
18. References

Initially prepare methodology and mathematical sections only.

Populate results and conclusion claims after experiments are completed.

Ensure the final manuscript follows the conference page limit rather than an arbitrary document length.

---

# 20. DEVELOPMENT PHASES

## Phase I — Research foundation

- Inspect and initialize repository.
- Verify hardware environment.
- Establish mathematical definitions.
- Verify academic references.
- Design research protocol.
- Audit candidate dataset licenses.
- Implement corpus ingestion and manifests.
- Build bounded multidomain smoke-test corpus.

## Phase II — Dataset and tokenizer engineering

- Construct primary multidomain corpus.
- Train three tokenizer families.
- Validate reconstruction and offset mappings.
- Develop RoPE-PosDist-Bench.
- Perform intrinsic positional distortion analysis.
- Generate preliminary figures.

## Phase III — Model architecture

- Implement primary 5.25M-parameter SLM.
- Implement all three positional encodings.
- Verify mathematical and numerical correctness.
- Perform CPU and GPU smoke tests.
- Estimate training requirements.

## Phase IV — Pilot experiments

- Train small pilot configurations.
- Evaluate memory consumption and throughput.
- Validate retrieval tasks.
- Test bits-per-byte calculations.
- Establish feasible compute budgets.
- Identify implementation and methodology defects.

## Phase V — Primary experiments

- Execute the approved experimental matrix.
- Run independent seeds.
- Evaluate all five domains.
- Record all experiment metadata.
- Preserve resumable checkpoints.

## Phase VI — Extended experiments

- Conduct compute-matched comparisons.
- Conduct vocabulary-size ablations.
- Evaluate alternative position scaling.
- Perform context-length experiments.
- Evaluate larger model configurations if feasible.

## Phase VII — Scientific validation

- Perform statistical analysis.
- Generate final scientific figures.
- Investigate negative results.
- Audit experimental integrity.
- Verify reproducibility.

## Phase VIII — Research publication

- Complete the conference manuscript.
- Prepare GitHub release.
- Prepare Hugging Face artifacts.
- Generate supplementary research materials.
- Prepare reproducibility documentation.

---

# 21. NON-NEGOTIABLE RESEARCH INTEGRITY RULES

- Never fabricate results.
- Never fabricate references.
- Never manipulate experiments to favour CA-RoPE.
- Never use test data for tokenizer training or hyperparameter selection.
- Never claim statistical significance without appropriate tests.
- Never compare incompatible likelihood metrics.
- Never conceal failed experiments.
- Never report hypothetical measurements as actual results.
- Never claim superiority or novelty without sufficient evidence.
- Never exceed available GPU memory intentionally.
- Never silently substitute a different research objective.
- Never perform expensive full-scale training before feasibility verification.

Use measured evidence as the source of truth.

---

# 22. AUTONOMOUS EXECUTION DIRECTIVE

Begin implementation immediately.

First:

1. Inspect the repository and local environment.
2. Create a dedicated research development branch.
3. Initialize the modular repository.
4. Save this directive as MASTER_RESEARCH_DIRECTIVE.md.
5. Create RESEARCH_PROTOCOL.md.
6. Perform preliminary literature and novelty verification.
7. Implement dataset download and preprocessing infrastructure.
8. Construct a bounded five-domain smoke-test corpus.
9. Implement the initial tokenization and mathematical analysis modules.
10. Execute automated tests.
11. Generate actual preliminary measurements.
12. Commit verified changes.

Do not stop after producing a roadmap. Perform actual implementation and verification.

At the end of the current execution, provide:

- Files created and modified
- Git branch and commit hash
- Environment verification
- Dataset sources and verified sizes
- Mathematical modules implemented
- Tokenizer implementation status
- Test execution results
- Actual experimental measurements, if available
- GPU and storage utilization, if measured
- Known limitations
- Failed or blocked tasks
- Remaining research work
- Recommended next execution milestone

Maintain an experiment registry and requirements traceability matrix so subsequent development can resume without losing context.

Do not launch the complete 27-run or 54-run training matrix during the initial execution.

Proceed through Phase I and the feasible portions of Phase II, ensuring that every completed milestone has executable evidence.

BEGIN RESEARCH IMPLEMENTATION.

## Phase V continuation

The active Phase V protocol is in [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md).
The initial target is 10 MB of actual training-split exposure for each of the
27 registered runs. The separate compute-matched queue requires an explicit
FLOP budget. Completed runs and evidence are indexed in the experiment registry.
