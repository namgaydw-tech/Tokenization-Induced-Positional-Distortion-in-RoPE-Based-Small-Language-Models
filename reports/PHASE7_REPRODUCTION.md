# Phase VII reproduction

The frozen Phase V manifest and primary checkpoint paths are retained. New artifacts live under `D:/RoPE_Research/experiments/phase7`. A complete evaluation bundle has `run.json`, `checkpoint.pt`, `eval/evaluation.json` and `eval/retrieval.parquet`. The audit checks all identities and hashes over the frozen common set. The compute replay also checks each update's padded lengths and cost and confirms that the next update exceeds the remaining cap.

## Compute-matched queue

From the repository root in PowerShell, use the same paths and arguments for a fresh execution on the original frozen inputs or to resume a stopped worker. An active worker owns its output. The existing outputs and checkpoint identities are the source of truth.

```powershell
$base = 'D:/RoPE_Research'
$phase = "$base/experiments/phase5"
$out = "$base/experiments/phase7"
$py = "$base/venvs/phase234/Scripts/python.exe"
$frozen = "$phase/frozen"
$corpus = "$base/datasets/external-010-final/corpus.parquet"
$tokenizers = "$base/experiments/phase234-external-8192/tokenizers"
$bench = "$base/datasets/posdist-006-v2/raw.parquet"

Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object CommandLine -match '-m rope_research\.phase'
nvidia-smi --query-compute-apps=pid,process_name --format=csv

& $py -m rope_research.phase5_queue --config configs/experiments/phase5.json `
    --gate "$phase/gate.json" --corpus $corpus --frozen $frozen `
    --fit "$frozen/retrieval-256.json" --tokenizers $tokenizers --benchmark $bench `
    --output "$out/compute" --seeds 42 123 2027 --flops 232092325183488
```

## Ordered follow-up

Once the compute queue is complete and any earlier follow-up process has exited, run the following from the repository root. The argument `-ComputePid` is optional and lets the script wait for a verified live compute worker (and capture its queue wall time).

```powershell
pwsh -NoProfile -File ./scripts/phase7_continue.ps1
```

The script compares both regimes, records the prospective fixed-seed protocol and confirms local disk capacity. It then executes and verifies the 45-run independent exposure matrix. It runs the HDFS sensitivity models, the short retrieval positive controls and the context-length ablation sequentially. Run identities, a follow-up lease and a stage journal support recovery. The 80% practice-validation threshold is assessed after the fixed retrieval budget. No matrix expands automatically.

The final export is generated beneath `D:/RoPE_Research/experiments/phase7/release`. It joins the three run ledgers, records the bounded pilot checkpoint hashes, and packages verified vector PDF, SVG, 300 DPI PNG and aggregate figure measurements in `phase7-figures.zip`. It also creates a standalone LaTeX results fragment for manuscript integration.

## Environment

Use CPython 3.13 on Windows and the version-pinned packages in `requirements-phase7-lock.txt`. The execution GPU is an NVIDIA RTX 4050 Laptop GPU. The official Windows PyTorch 2.10.0 CUDA 12.8 wheel SHA-256 appears in `ENVIRONMENT.md`. Install the wheel separately into the venv before resolving the lock. For this platform the PyTorch CUDA index can be provided with `--extra-index-url https://download.pytorch.org/whl/cu128`. Install this project editable with `--no-deps` after syncing dependencies. The environment lock pins package versions, with byte-level pinning recorded for the CUDA wheel.

## Provenance

`compute-wall.json` records queue wall time when the follow-up attaches to the active compute PID. `stages.jsonl` logs the remaining queue stages. Optimizer time comes from the per-step histories and excludes evaluations and most I/O. On the restarted original exposure queue, elapsed time for all segments is unavailable. Record the sum of final train segments separately from the restart gap and any end-to-end estimate.
