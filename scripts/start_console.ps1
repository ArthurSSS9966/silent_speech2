param(
    [string]$Bundle = 'prepared/release-raw-diagnostic-v2/bundle.json',
    [string]$Fixture = 'prepared/release-raw-diagnostic-v2/fixture.json',
    [int]$Port = 8765
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$Python = Join-Path (Get-Location) '.conda/mona_minimal/python.exe'
if (!(Test-Path -LiteralPath $Bundle) -or !(Test-Path -LiteralPath $Fixture)) {
    throw 'Missing local bundle/fixture. Follow SOFTWARE_HANDOFF.md to export verified assets.'
}
$env:MONA_BUNDLE = (Resolve-Path -LiteralPath $Bundle).Path
$env:MONA_FIXTURE = (Resolve-Path -LiteralPath $Fixture).Path
$env:MONA_AUDIO_DIR = Join-Path (Get-Location) 'prepared/audio'
Write-Host "Local console: http://127.0.0.1:$Port (Ctrl+C to stop). Replay is not live input."
& $Python -m uvicorn mona_runtime.service:app --host 127.0.0.1 --port $Port --ws-max-size 262144 --ws-max-queue 4
exit $LASTEXITCODE
