param(
    [int]$QueueProcessId = 0,
    [ValidateSet('compute', 'practice', 'both')][string]$Kind = 'both'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$phase = 'D:/RoPE_Research/experiments/phase5'
$out = 'D:/RoPE_Research/experiments/phase6'
$py = 'D:/RoPE_Research/venvs/phase234/Scripts/python.exe'
$corpus = 'D:/RoPE_Research/datasets/external-010-final/corpus.parquet'
$benchmark = 'D:/RoPE_Research/datasets/posdist-006-v2/raw.parquet'
$tokenizers = 'D:/RoPE_Research/experiments/phase234-external-8192/tokenizers'
$env:MPLCONFIGDIR = 'D:/RoPE_Research/cache/matplotlib'
New-Item -ItemType Directory -Path $out -Force | Out-Null
$lease = [IO.File]::Open("$out/followup.lock", 'OpenOrCreate', 'ReadWrite', 'None')
try {
    if ($QueueProcessId -gt 0) {
        $worker = Get-CimInstance Win32_Process -Filter "ProcessId=$QueueProcessId"
        if ($worker -and $worker.CommandLine -notlike '*rope_research.phase5_queue*') {
            throw 'Supplied PID is not the primary queue'
        }
        if ($worker) {
            while (Get-Process -Id $QueueProcessId -ErrorAction SilentlyContinue) {
                Start-Sleep -Seconds 30
            }
        }
    }
    $queue = Get-Content -Raw "$phase/primary/queue.json" | ConvertFrom-Json
    if ($queue.state -ne 'complete' -or $queue.runs -ne 27) {
        throw 'The primary queue must finish before the follow-up GPU pilots'
    }
    Set-Location -LiteralPath $repo
    & $py -m rope_research.phase6_audit --root "$phase/primary" --config configs/experiments/phase5.json --frozen "$phase/frozen" --fit "$phase/frozen/retrieval-256.json" --output "$out/audit"
    if ($LASTEXITCODE) { throw 'Primary verification failed' }
    & $py -m rope_research.phase6_pilots --phase $phase --audit "$out/audit" --corpus $corpus --tokenizers $tokenizers --benchmark $benchmark --output "$out/pilots" --kind $Kind
    if ($LASTEXITCODE) { throw 'A bounded Phase VI pilot failed' }
} finally {
    $lease.Dispose()
}
