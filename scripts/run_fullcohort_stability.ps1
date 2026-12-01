param(
    [string]$Config = 'configs/causal-primary-stable-v2.json',
    [string]$Output = 'prepared/fullcohort-stability-20261021-v2'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = (Resolve-Path -LiteralPath '.conda/mona_train/python.exe').Path
$protocol = Get-Content -LiteralPath configs/fullcohort-stability-v2.json -Raw | ConvertFrom-Json
if (Test-Path -LiteralPath $Output) { throw 'Existing stability run must not be overwritten or silently resumed.' }
& $python -m mona_runtime.training --config $Config --prepared prepared/mona-data-v1 --output $Output --loss-mode ctc --epochs $protocol.validation_epochs
if ($LASTEXITCODE -ne 0) { throw "Stability trial failed with exit code $LASTEXITCODE; primary remains gated." }
& $python scripts/verify_fullcohort_stability.py --run $Output --config $Config
if ($LASTEXITCODE -ne 0) { throw 'Full-cohort stability gate failed; no primary launch is authorized by this trial.' }
