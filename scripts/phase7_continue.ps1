param(
    [int]$ComputePid = 0
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$base = 'D:/RoPE_Research'
$phase = "$base/experiments/phase5"
$out = "$base/experiments/phase7"
$py = "$base/venvs/phase234/Scripts/python.exe"
$corpus = "$base/datasets/external-010-final/corpus.parquet"
$benchmark = "$base/datasets/posdist-006-v2/raw.parquet"
$tokenizers = "$base/experiments/phase234-external-8192/tokenizers"
$config = 'configs/experiments/phase5.json'
$repConfig = 'configs/experiments/phase7_replication.json'
$frozen = "$phase/frozen"
$fit = "$frozen/retrieval-256.json"
$seeds = @(314, 2718, 4096, 8191, 10007)
$env:MPLCONFIGDIR = "$base/cache/matplotlib"
Set-Location -LiteralPath $repo
New-Item -ItemType Directory -Path $out -Force | Out-Null
$lease = [IO.File]::Open("$out/followup.lock", 'OpenOrCreate', 'ReadWrite', 'None')

function Read-Json($Path) { Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json }
function Hash-File($Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Save-Json($Path, $Data) {
    $Data | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath "$Path.tmp" -Encoding utf8NoBOM
    [IO.File]::Move("$Path.tmp", $Path, $true)
}
function Invoke-Research($Module, $Arguments) {
    & $py -m "rope_research.$Module" @Arguments
    if ($LASTEXITCODE) { throw "$Module exited with code $LASTEXITCODE" }
}
function Assert-Queue($Path, $Count) {
    $queue = Read-Json "$Path/queue.json"
    if ($queue.state -ne 'complete' -or $queue.runs -ne $Count) {
        throw "Expected $Count completed runs in $Path"
    }
}
function Assert-GpuIdle {
    $workers = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.CommandLine -match '-m rope_research\.(phase5|phase5_eval|phase5_queue|phase7_logs|phase7_context|phase7_retrieval)\b'
    }
    if ($workers) { throw "A research GPU worker is active: $($workers.ProcessId -join ', ')" }
    $gpuWorkers = nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE) { throw 'Could not check NVIDIA compute processes' }
    # WDDM also lists graphics applications. Guard the Python/CUDA workers.
    if ($gpuWorkers -match '(?i)^\d+,.*[\\/]python(?:w)?\.exe\s*$') {
        throw 'A Python process is listed in NVIDIA compute accounting'
    }
}
function Journal($Stage, $Event) {
    $entry = @{ stage = $Stage; event = $Event; time = [DateTimeOffset]::Now.ToString('o') }
    $entry | ConvertTo-Json -Compress | Add-Content -LiteralPath "$out/stages.jsonl" -Encoding utf8NoBOM
}

try {
    if ($ComputePid) {
        $worker = Get-CimInstance Win32_Process -Filter "ProcessId=$ComputePid"
        if ($worker -and ($worker.CommandLine -notlike '*rope_research.phase5_queue*' -or
                          $worker.CommandLine -notlike '*phase7/compute*')) {
            throw 'Supplied PID is not the Phase VII compute queue'
        }
        if ($worker) {
            $started = [DateTimeOffset](Get-Process -Id $ComputePid).StartTime
            Wait-Process -Id $ComputePid
            Save-Json "$out/compute-wall.json" @{
                start = $started.ToString('o')
                end = ([DateTimeOffset](Get-Item "$out/compute/queue.json").LastWriteTime).ToString('o')
            }
        }
    }
    Assert-Queue "$out/compute" 27
    Assert-GpuIdle
    $analysis = @('--exposure', "$phase/primary", '--compute', "$out/compute", '--config', $config,
        '--frozen', $frozen, '--fit', $fit, '--geometry', "$phase/geometry/geometry.parquet",
        '--output', "$out/analysis")

    if (!(Test-Path "$out/analysis/compute-shapes/index.csv")) {
        Journal 'compute-comparison' 'start'
        Invoke-Research phase7_analysis ($analysis + @('--corpus', $corpus, '--tokenizers', $tokenizers))
        Journal 'compute-comparison' 'end'
    }

    $registrationPath = "$out/replication-registration.json"
    $gate = Read-Json "$phase/gate.json"
    if ($gate.protocol_sha256 -ne (Hash-File $config)) { throw 'Original feasibility gate mismatch' }
    $inherited = Read-Json $config
    $inherited.seeds = $seeds
    if (($inherited | ConvertTo-Json -Compress -Depth 12) -ne
        ((Read-Json $repConfig) | ConvertTo-Json -Compress -Depth 12)) { throw 'Replication changed beyond seeds' }
    $contract = [ordered]@{
        plan = Hash-File 'configs/experiments/phase7-replication-plan.md'
        configuration = Hash-File $repConfig
        original_configuration = Hash-File $config
        original_gate = Hash-File "$phase/gate.json"
        exposure_ledger = Hash-File "$out/analysis/exposure/verified-runs.csv"
        compute_ledger = Hash-File "$out/analysis/compute/verified-runs.csv"
        compute_shapes = Hash-File "$out/analysis/compute-shapes/index.csv"
        paired_regimes = Hash-File "$out/analysis/regime-paired-seeds.csv"
        corpus = Hash-File $corpus
        benchmark = Hash-File $benchmark
        train = Hash-File "$frozen/train.json"
        validation = Hash-File "$frozen/validation.json"
        test = Hash-File "$frozen/test.json"
        fit = Hash-File $fit
        analysis = Hash-File 'src/rope_research/phase7_analysis.py'
        training = Hash-File 'src/rope_research/phase5.py'
        queue = Hash-File 'src/rope_research/phase5_queue.py'
    }
    if (Test-Path $registrationPath) {
        $prior = Read-Json $registrationPath
        foreach ($key in $contract.Keys) {
            if ($prior.sha256.$key -ne $contract[$key]) { throw "Registered input changed: $key" }
        }
    } else {
        if (Test-Path "$out/replication") { throw 'Replication output predates registration' }
        $original = Read-Json "$out/analysis/exposure/verification.json"
        $referenceBytes = (Get-ChildItem "$phase/primary" -Filter checkpoint.pt -File -Recurse |
            Measure-Object Length -Sum).Sum
        $reserve = [long]($referenceBytes * 45 / 27 * 3 + 2GB)
        $free = (Get-PSDrive -Name D).Free
        if ($free -lt $reserve) { throw 'Insufficient space for fixed replication and pilots' }
        $wallRate = $null
        if (Test-Path "$out/compute-wall.json") {
            $wall = Read-Json "$out/compute-wall.json"
            $hours = (([DateTimeOffset]$wall.end) - ([DateTimeOffset]$wall.start)).TotalHours
            if (Test-Path "$out/compute-first-segment.json") {
                $earlier = Read-Json "$out/compute-first-segment.json"
                $hours += (([DateTimeOffset]$earlier.end) - ([DateTimeOffset]$earlier.start)).TotalHours
            }
            $wallRate = $hours / 27
        }
        Save-Json $registrationPath ([ordered]@{
            registered_at = [DateTimeOffset]::Now.ToString('o')
            branch = git branch --show-current
            code_commit = git rev-parse HEAD
            seeds = $seeds
            planned_runs = 45
            sha256 = $contract
            budget = @{
                optimizer_hours_estimated_from_exposure = $original.optimizer_seconds * 45 / 27 / 3600
                wall_hours_from_compute_queue_rate = if ($wallRate) { $wallRate * 45 } else { $null }
                reserved_wall_hours = if ($wallRate) { [Math]::Max(4, $wallRate * 45 * 1.25) } else { 6 }
                checkpoint_and_artifact_reserve_bytes = $reserve
                free_before_launch_bytes = $free
            }
        })
        Journal 'replication-registration' 'end'
    }
    $gate.protocol_sha256 = $contract.configuration
    Save-Json "$out/replication-gate.json" $gate
    $ready = Test-Path "$out/replication/queue.json"
    if (!$ready -or (Read-Json "$out/replication/queue.json").state -ne 'complete') {
        Assert-GpuIdle
        Journal 'independent-replication' 'start'
        Invoke-Research phase5_queue (@('--config', $repConfig, '--gate', "$out/replication-gate.json",
            '--corpus', $corpus, '--frozen', $frozen, '--fit', $fit, '--tokenizers', $tokenizers,
            '--benchmark', $benchmark, '--output', "$out/replication", '--seeds') + $seeds)
        Journal 'independent-replication' 'end'
    }
    Assert-Queue "$out/replication" 45

    $logs = "$out/logs"
    if (!(Test-Path "$logs/log-sensitivity.csv")) {
        Assert-GpuIdle
        Journal 'logs' 'start'
        if (!(Test-Path "$logs/dataset.json")) { Invoke-Research phase7_logs @($logs, '--source', $corpus) }
        $checkpoints = @()
        foreach ($mode in @('standard', 'character', 'rescaled')) {
            $path = "$logs/$mode"
            if (!(Test-Path "$path/run.json") -or !(Read-Json "$path/run.json").complete) {
                Invoke-Research phase5 @('--corpus', "$logs/corpus.parquet", '--frozen', "$logs/frozen",
                    '--tokenizer', "$logs/tokenizer.json", '--mode', $mode, '--bytes', '800000', '--output', $path)
            }
            $checkpoints += "$path/checkpoint.pt"
        }
        Invoke-Research phase7_logs (@($logs, '--checkpoints') + $checkpoints)
        Journal 'logs' 'end'
    }
    if (!(Test-Path "$out/retrieval/results.json")) {
        Assert-GpuIdle
        Journal 'retrieval' 'start'
        Invoke-Research phase7_retrieval @('--tokenizer', "$tokenizers/bpe/tokenizer.json",
            '--output', "$out/retrieval")
        Journal 'retrieval' 'end'
    }
    if (!(Test-Path "$out/context/context.json")) {
        Assert-GpuIdle
        Journal 'context' 'start'
        Invoke-Research phase7_context @('--corpus', $corpus, '--frozen', $frozen,
            '--tokenizer', "$tokenizers/bpe/tokenizer.json", '--output', "$out/context")
        Journal 'context' 'end'
    }
    Journal 'final-statistics' 'start'
    Invoke-Research phase7_analysis ($analysis + @('--replication', "$out/replication",
        '--replication-config', $repConfig))
    Journal 'final-statistics' 'end'

    Journal 'publication-export' 'start'
    & $py scripts/phase7_publication.py $out --release "$out/release" --latex "$out/release/results.phase7.tex"
    if ($LASTEXITCODE) { throw "Publication export exited with code $LASTEXITCODE" }
    Journal 'publication-export' 'end'
} finally {
    $lease.Dispose()
}
