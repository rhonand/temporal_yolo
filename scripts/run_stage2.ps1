param(
    [switch]$Train,
    [string]$Name = "motion_stage2"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
try {
    $python = Join-Path $root "ouster-env\Scripts\python.exe"
    $sourceRun = "runs/temporal/motion_joint100"
    $checkpoint = Join-Path $sourceRun "best.pth"
    $config = Get-Content -LiteralPath "$sourceRun/args.json" -Raw | ConvertFrom-Json
    $best = Import-Csv -LiteralPath "$sourceRun/results.csv" |
        Sort-Object -Property { [double]$_.'metrics/mAP50-95(B)' } -Descending | Select-Object -First 1
    if ([int]$best.epoch -ne 87) { throw "Expected epoch 87 as the source detection checkpoint." }
    if ($Name -notmatch '^[a-zA-Z0-9_-]+$') { throw "Use a simple run name." }
    $output = "runs/temporal/$Name"
    if (-not $Train) {
        $output += "_preflight_" + (Get-Date -Format "yyyyMMdd_HHmmss")
    }
    if (Test-Path -LiteralPath $output) { throw "Run exists. Choose a different -Name." }
    $options = @(
        "-u", "train_temporal.py", "--weights", $config.weights,
        "--root", $config.root, "--frozen-checkpoint", $checkpoint,
        "--motion-only", "--mode", "ordered", "--interval", "0.1", "--match-interval", "0.2",
        "--horizon", "0.5", "--lr", "0.001", "--epochs", "30", "--motion-patience", "5",
        "--imgsz", "640", "--batch", "4", "--workers", "2", "--seed", "0",
        "--device", "cuda:0", "--output", $output
    )
    if (-not $Train) { $options += "--preflight" }
    Write-Host "Output directory: $output"
    & $python @options
    if ($LASTEXITCODE -ne 0) { throw "Stage 2 exited with code $LASTEXITCODE." }
} finally {
    Pop-Location
}
