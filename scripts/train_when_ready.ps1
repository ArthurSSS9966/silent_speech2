param(
    [Parameter(Mandatory=$true)][string]$Python,
    [string]$Config = 'configs/causal-primary.json',
    [string]$Output = 'prepared/causal-primary-v1',
    [ValidateSet('ctc','cross','supervised','joint')][string]$LossMode = 'ctc',
    [int]$MinimumFreeMiB = 18000,
    [string]$Resume = ''
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$available = @(& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if ($LASTEXITCODE -ne 0 -or $available.Count -ne 1 -or [int]$available[0] -lt $MinimumFreeMiB) {
    throw "GPU not ready. Existing processes are never stopped by this launcher."
}
& $Python -c "import torch; assert torch.cuda.is_available(), 'CUDA-enabled PyTorch is required'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'Training runtime check failed' }
$arguments = @('-m','mona_runtime.training','--config',$Config,'--prepared','prepared/mona-data-v1','--output',$Output,'--loss-mode',$LossMode)
if ($Resume) { $arguments += @('--resume',$Resume) }
& $Python @arguments
exit $LASTEXITCODE
