param(
    [string]$Readiness = 'reports/paper-reproduction-readiness-20261023-v3.json',
    [string]$Output = 'prepared/paper-reproduction-20261023-2000',
    [string]$LogDirectory = 'reports/launch-paper-20261023-2000',
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$root = (Get-Location).Path
$configPath = (Resolve-Path -LiteralPath 'configs/paper-reproduction-v1.json').Path
$config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
$earliest = [DateTimeOffset]::Parse($config.schedule_not_before)
$latest = [DateTimeOffset]::Parse($config.schedule_latest_dispatch)
$now = [DateTimeOffset]::UtcNow
if (-not $CheckOnly -and ($now -lt $earliest -or $now -gt $latest)) {
    throw 'Outside the authorized 2026-10-23 20:00-20:15 America/Los_Angeles dispatch window.'
}
$evidence = Get-Content -LiteralPath $Readiness -Raw | ConvertFrom-Json
if ($evidence.cpu_verified -ne $true -or $evidence.regression_exit_code -ne 0) {
    throw 'CPU parity/regressions have not passed; do not dispatch.'
}
foreach ($entry in $evidence.source_sha256.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath $entry.Name -Algorithm SHA256).Hash.ToLower() -ne $entry.Value) {
        throw "CPU-tested source/config changed: $($entry.Name)"
    }
}
if ((Get-FileHash -LiteralPath $evidence.regression_log -Algorithm SHA256).Hash.ToLower() -ne $evidence.regression_log_sha256) {
    throw 'Regression evidence changed.'
}
if ((Get-FileHash -LiteralPath $config.baseline_model -Algorithm SHA256).Hash.ToLower() -ne $evidence.baseline_model_sha256 -or
    (Get-FileHash -LiteralPath $config.baseline_diagnostic_index -Algorithm SHA256).Hash.ToLower() -ne $evidence.baseline_diagnostic_index_sha256) {
    throw 'Protected baseline artifact changed.'
}
$index = Join-Path $config.index 'index.json'
if (-not (Test-Path -LiteralPath $index)) { throw 'Qualified data index is incomplete; do not launch or rebuild implicitly.' }
$indexMetadata = Get-Content -LiteralPath $index -Raw | ConvertFrom-Json
if ($indexMetadata.profile -ne 'session-disjoint' -or $indexMetadata.test_access -ne $false -or
    $config.preserve_all_frozen_holdouts -ne $true -or
    (Get-FileHash -LiteralPath (Join-Path $config.prepared 'provenance.json') -Algorithm SHA256).Hash.ToLower() -ne $evidence.data_sha256) {
    throw 'Frozen holdout/data policy mismatch.'
}
$matching = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'mona_runtime[./\\]training|train_fullwidth_probe|validate_per_repair|run_paper_reproduction|verify_paper_readiness'
})
if ($matching.Count) { throw "Training or preparation already active: $($matching.ProcessId -join ',')" }
if ((Test-Path -LiteralPath $Output) -or (Test-Path -LiteralPath $LogDirectory)) {
    throw 'Existing output/dispatch marker: inspect, never overwrite or restart.'
}
$gpu = @(& nvidia-smi --query-gpu=name,memory.free --format=csv,noheader,nounits)
if ($LASTEXITCODE -ne 0 -or $gpu.Count -ne 1 -or $gpu[0] -notmatch 'RTX 4090,\s*(\d+)') {
    throw 'Expected one RTX 4090; no other job will be stopped.'
}
$freeVram = [int]$Matches[1]
$freeRam = [int64](Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024
if ($freeVram -lt $config.minimum_free_vram_mib -or $freeRam -lt $config.minimum_free_ram_mib) {
    throw "Insufficient free resources: VRAM=$freeVram MiB; RAM=$freeRam MiB."
}
if ($CheckOnly) {
    [ordered]@{status='preflight-only'; dispatch=$false; free_vram_mib=$freeVram; free_ram_mib=$freeRam;
        index_sha256=(Get-FileHash $index -Algorithm SHA256).Hash.ToLower()} | ConvertTo-Json
    exit 0
}
$python = (Resolve-Path -LiteralPath '.conda/mona_train/python.exe').Path
$script = (Resolve-Path -LiteralPath 'scripts/run_paper_reproduction.py').Path
$outputPath = [IO.Path]::GetFullPath((Join-Path $root $Output))
New-Item -ItemType Directory -Path $LogDirectory | Out-Null
$logRoot = (Resolve-Path -LiteralPath $LogDirectory).Path
$lock = [IO.File]::Open((Join-Path $logRoot 'dispatch.lock'), [IO.FileMode]::CreateNew)
$lock.Dispose()
$stdout = Join-Path $logRoot 'stdout.log'
$stderr = Join-Path $logRoot 'stderr.log'
$arguments = "-u `"$script`" --config `"$configPath`" --output `"$outputPath`" --continue-if-passed"
$receipt = [ordered]@{
    status='dispatching'; task_id='mona-w03-failure-analysis'; start_utc=$now.ToString('o');
    start_local=[TimeZoneInfo]::ConvertTime($now, [TimeZoneInfo]::FindSystemTimeZoneById('Pacific Standard Time')).ToString('o');
    command="`"$python`" $arguments"; launcher_pid=$PID; actual_python_pid=$null;
    output=$outputPath; stdout=$stdout; stderr=$stderr; readiness=$Readiness;
    readiness_sha256=(Get-FileHash $Readiness -Algorithm SHA256).Hash.ToLower();
    config_sha256=(Get-FileHash $configPath -Algorithm SHA256).Hash.ToLower();
    index_sha256=(Get-FileHash $index -Algorithm SHA256).Hash.ToLower();
    free_vram_mib=$freeVram; free_ram_mib=$freeRam;
    dispatch_scope='Two matched 30-epoch validations; resume candidate to200total only if every efficacy gate passes.';
    actual_cuda_optimization_verified=$false; full_training_started=$false; model_quality_qualified=$false
}
$receiptPath = Join-Path $logRoot 'launch.json'
try {
    $receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
    $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $receipt.actual_python_pid = $process.Id
    $receipt.status = 'validation-dispatched-unverified'
} catch {
    $receipt.status = 'dispatch-failed'
    $receipt.error = $_.Exception.Message
    throw
} finally {
    $receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
}
$receipt | ConvertTo-Json -Depth 6
