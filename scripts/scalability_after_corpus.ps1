$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$base = if ($env:ROPE_RESEARCH_ROOT) { $env:ROPE_RESEARCH_ROOT } else { 'D:/RoPE_Research' }
$python = if ($env:ROPE_PYTHON) { $env:ROPE_PYTHON } else { "$base/venvs/phase234/Scripts/python.exe" }
$out = "$base/experiments/scalability-validation"
$corpus = "$base/datasets/external-100-v1/corpus.parquet"
$benchmark = "$base/datasets/posdist-006-v2/raw.parquet"
$env:RAYON_NUM_THREADS = '4'
$env:TOKENIZERS_PARALLELISM = 'true'
$env:MPLCONFIGDIR = "$base/cache/matplotlib"
$env:PYTHONUNBUFFERED = '1'
New-Item -ItemType Directory -Force $out | Out-Null
$lease = [IO.File]::Open("$out/tokenizer.lock", 'OpenOrCreate', 'ReadWrite', 'None')
try {
    & $python scripts/audit_scalability_corpus.py $corpus $benchmark "$out/corpus-audit.json"
    if ($LASTEXITCODE) { throw 'Corpus or split audit failed' }
    & $python -m rope_research.tokenization.scalability --corpus $corpus --output "$out/vocabulary"
    if ($LASTEXITCODE) { throw 'Intrinsic tokenizer sweep failed' }
    & $python scripts/scalability_report.py "$out/vocabulary" "$out/figures"
    if ($LASTEXITCODE) { throw 'Publication figure generation failed' }
} finally {
    $lease.Dispose()
}
