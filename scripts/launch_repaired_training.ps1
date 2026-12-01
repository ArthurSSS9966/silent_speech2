param(
    [Parameter(Mandatory=$true)][string]$GateReport,
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][string]$LogDirectory,
    [string]$Config = 'configs/causal-primary-repaired-v1.json'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$root = (Get-Location).Path
$python = Join-Path $root '.conda/mona_train/python.exe'
$configPath = (Resolve-Path -LiteralPath $Config).Path
$gatePath = (Resolve-Path -LiteralPath $GateReport).Path
$gate = Get-Content -LiteralPath $gatePath -Raw | ConvertFrom-Json
$requiredGates = @('fullwidth_tiny_overfit','tiny_full_learning_rate','pilot_training_learned',
    'pilot_development_noncollapsed','input_dependence','strict_export_matches_best_checkpoint',
    'optimizer_scheduler_resume_contract','no_persistent_collapse','matched_development_improvement',
    'pilot_scope_is_subset','cpu_serving_compatibility')
foreach ($name in $requiredGates) {
    if ($gate.gates.$name -ne $true) { throw "Missing or failed repair gate: $name" }
}
if ($gate.passed -ne $true -or @($gate.gates.PSObject.Properties | Where-Object Value -ne $true).Count) {
    throw 'Repair gates have not passed; no primary launch.'
}
if ((Get-FileHash -LiteralPath $configPath -Algorithm SHA256).Hash.ToLower() -ne $gate.config_sha256) {
    throw 'Training configuration changed after verification.'
}
if ((Get-FileHash -LiteralPath $gate.tiny_report -Algorithm SHA256).Hash.ToLower() -ne $gate.tiny_report_sha256 -or
    (Get-FileHash -LiteralPath (Join-Path $gate.pilot 'model.pt') -Algorithm SHA256).Hash.ToLower() -ne $gate.pilot_model_sha256 -or
    (Get-FileHash -LiteralPath $gate.cpu_report -Algorithm SHA256).Hash.ToLower() -ne $gate.cpu_report_sha256) {
    throw 'Validated diagnostic artifacts changed.'
}
foreach ($entry in $gate.source_sha256.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath $entry.Name -Algorithm SHA256).Hash.ToLower() -ne $entry.Value) {
        throw "Validated source changed: $($entry.Name)"
    }
}
if ((Get-FileHash -LiteralPath 'prepared/mona-data-v1/provenance.json' -Algorithm SHA256).Hash.ToLower() -ne $gate.data_sha256) {
    throw 'Frozen data provenance changed after verification.'
}
$matching = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'mona_runtime[./\\]training|train_fullwidth_probe\.py'
})
if ($matching.Count) { throw "Matching training already active: $($matching.ProcessId -join ',')" }
if (Test-Path -LiteralPath $Output) { throw 'Output already exists; inspect instead of overwriting or resuming.' }
if (Test-Path -LiteralPath $LogDirectory) { throw 'Launch marker/log directory already exists; inspect instead of dispatching twice.' }
$available = @(& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if ($LASTEXITCODE -ne 0 -or $available.Count -ne 1 -or [int]$available[0] -lt 18000) {
    throw 'GPU preflight failed; existing jobs are never stopped.'
}
New-Item -ItemType Directory -Path $LogDirectory | Out-Null
$logRoot = (Resolve-Path -LiteralPath $LogDirectory).Path
$lock = [IO.File]::Open((Join-Path $logRoot 'dispatch.lock'), [IO.FileMode]::CreateNew)
$lock.Dispose()
$stdout = Join-Path $logRoot 'stdout.log'
$stderr = Join-Path $logRoot 'stderr.log'
$outputPath = [IO.Path]::GetFullPath((Join-Path $root $Output))
$launcher = Join-Path $root 'scripts/train_when_ready.ps1'
$arguments = "-NoProfile -NonInteractive -File `"$launcher`" -Python `"$python`" -Config `"$configPath`" -Output `"$outputPath`" -LossMode ctc -MinimumFreeMiB 18000"
$receipt = [ordered]@{
    status='dispatching'; start_utc=[DateTimeOffset]::UtcNow.ToString('o');
    start_local=[DateTimeOffset]::Now.ToString('o'); task_id='mona-w02-primary-run';
    config=$configPath; config_sha256=$gate.config_sha256; gate_report=$gatePath;
    launcher_sha256=(Get-FileHash -LiteralPath $launcher -Algorithm SHA256).Hash.ToLower();
    gate_report_sha256=(Get-FileHash -LiteralPath $gatePath -Algorithm SHA256).Hash.ToLower();
    gpu_free_before_mib=[int]$available[0]; output=$outputPath; stdout=$stdout; stderr=$stderr;
    command="powershell.exe $arguments"; launcher_pid=$null; python_child_pids=@();
    training_started_verified=$false; model_quality_qualified=$false
}
$receiptPath = Join-Path $logRoot 'launch.json'
$receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $receiptPath -Encoding utf8
try {
    $process = Start-Process -FilePath powershell.exe -ArgumentList $arguments -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $receipt.launcher_pid = $process.Id
    $receipt.status = 'dispatched-unverified'
    for ($attempt=0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Seconds 2
        $children = @(Get-CimInstance Win32_Process | Where-Object {
            $_.ParentProcessId -eq $process.Id -and $_.Name -eq 'python.exe' -and $_.CommandLine -match 'mona_runtime.training'
        })
        if ($children.Count) {
            $receipt.python_child_pids = @($children.ProcessId)
            $receipt.python_child_observed_utc = [DateTimeOffset]::UtcNow.ToString('o')
            break
        }
        if ($process.HasExited) { $receipt.status = 'launcher-exited-before-trainer'; break }
    }
} catch {
    $receipt.status = 'launch-failed'
    $receipt.error = $_.Exception.Message
    throw
} finally {
    $receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $receiptPath -Encoding utf8
}
$receipt | ConvertTo-Json -Depth 8
