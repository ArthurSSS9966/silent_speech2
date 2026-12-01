param(
    [string]$GateReport = 'reports/fullcohort-stability-gate-v2.json',
    [string]$Output = 'prepared/causal-primary-stable-20261022-0300',
    [string]$LogDirectory = 'reports/launch-stable-20261022-0300'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$root = (Get-Location).Path
$earliest = [DateTimeOffset]::Parse('2026-10-22T03:00:00-07:00')
$now = [DateTimeOffset]::UtcNow
if ($now -lt $earliest -or $now -gt $earliest.AddMinutes(15)) {
    throw 'Outside the human-authorized 2026-10-22 03:00-03:15 America/Los_Angeles launch window.'
}
$gatePath = (Resolve-Path -LiteralPath $GateReport).Path
$gate = Get-Content -LiteralPath $gatePath -Raw | ConvertFrom-Json
$required = @('completed_fullcohort_budget','beyond_previous_failure','recent_development_per',
    'recent_development_nonempty','no_late_development_regression','uncapped_frozen_full_cohort',
    'source_config_data_unchanged','strict_last_checkpoint_resume','training_probe_learned',
    'last_checkpoint_full_development_matches','input_dependence','no_persistent_collapse',
    'strict_serving_roundtrip','primary_recipe_capacity')
foreach ($name in $required) {
    if ($gate.gates.$name -ne $true) { throw "Missing or failed full-cohort gate: $name" }
}
if ($gate.passed -ne $true -or @($gate.gates.PSObject.Properties | Where-Object Value -ne $true).Count) {
    throw 'Full-cohort stability has not passed; skip the primary.'
}
$configPath = (Resolve-Path -LiteralPath $gate.config_path).Path
$checkpointPath = (Resolve-Path -LiteralPath $gate.resume_checkpoint).Path
foreach ($item in @(@($configPath,$gate.config_sha256), @($checkpointPath,$gate.resume_checkpoint_sha256),
    @($gate.protocol_path,$gate.protocol_sha256), @($gate.probe_path,$gate.probe_sha256),
    @('prepared/mona-data-v1/provenance.json',$gate.data_sha256))) {
    if ((Get-FileHash -LiteralPath $item[0] -Algorithm SHA256).Hash.ToLower() -ne $item[1]) {
        throw "Validated artifact changed: $($item[0])"
    }
}
foreach ($entry in $gate.source_sha256.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath $entry.Name -Algorithm SHA256).Hash.ToLower() -ne $entry.Value) {
        throw "Validated source changed: $($entry.Name)"
    }
}
$config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
if ($config.epochs -ne 200 -or $config.train_limit -ne 0 -or $config.dev_limit -ne 0 -or
    $config.train_ids -or $config.dev_ids -or $gate.resume_global_step -le 18144) {
    throw 'Invalid full-cohort continuation policy.'
}
$matching = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and
    $_.CommandLine -match 'mona_runtime[./\\]training|train_fullwidth_probe\.py|verify_fullcohort_stability\.py|diagnose_fullcohort\.py'
})
if ($matching.Count) { throw "Training/diagnostics already active: $($matching.ProcessId -join ',')" }
if ((Test-Path -LiteralPath $Output) -or (Test-Path -LiteralPath $LogDirectory)) {
    throw 'Existing output or launch marker: inspect, never overwrite/resume/relaunch automatically.'
}
$free = @(& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if ($LASTEXITCODE -ne 0 -or $free.Count -ne 1 -or [int]$free[0] -lt 18000) {
    throw 'GPU preflight failed; never stop other jobs.'
}
$python = (Resolve-Path -LiteralPath '.conda/mona_train/python.exe').Path
$launcher = (Resolve-Path -LiteralPath 'scripts/train_when_ready.ps1').Path
$outputPath = [IO.Path]::GetFullPath((Join-Path $root $Output))
New-Item -ItemType Directory -Path $LogDirectory | Out-Null
$logRoot = (Resolve-Path -LiteralPath $LogDirectory).Path
$lock = [IO.File]::Open((Join-Path $logRoot 'dispatch.lock'), [IO.FileMode]::CreateNew)
$lock.Dispose()
$stdout = Join-Path $logRoot 'stdout.log'
$stderr = Join-Path $logRoot 'stderr.log'
$arguments = "-NoProfile -NonInteractive -File `"$launcher`" -Python `"$python`" -Config `"$configPath`" -Output `"$outputPath`" -LossMode ctc -Resume `"$checkpointPath`" -MinimumFreeMiB 18000"
$receipt = [ordered]@{
    status='dispatching'; start_utc=[DateTimeOffset]::UtcNow.ToString('o');
    start_local=[DateTimeOffset]::Now.ToString('o'); task_id='mona-w02-primary-run';
    gate_report=$gatePath; gate_report_sha256=(Get-FileHash $gatePath -Algorithm SHA256).Hash.ToLower();
    config=$configPath; config_sha256=$gate.config_sha256;
    resume_checkpoint=$checkpointPath; resume_checkpoint_sha256=$gate.resume_checkpoint_sha256;
    resume_global_step=$gate.resume_global_step; budget='200 total epochs, including stability validation';
    output=$outputPath; stdout=$stdout; stderr=$stderr; gpu_free_before_mib=[int]$free[0];
    command="powershell.exe $arguments"; launcher_pid=$null; python_child_pids=@();
    training_started_verified=$false; model_quality_qualified=$false
}
$receiptPath = Join-Path $logRoot 'launch.json'
try {
    $receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $receiptPath -Encoding utf8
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
