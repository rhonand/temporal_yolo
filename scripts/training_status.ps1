param(
    [string]$Run = "runs/detect/mot17_v2_baseline"
)
$ErrorActionPreference = "Stop"
if (-not [System.IO.Path]::IsPathRooted($Run)) {
    $Run = Join-Path (Split-Path -Parent $PSScriptRoot) $Run
}
$csv = Join-Path $Run 'results.csv'
if (-not (Test-Path -LiteralPath $csv)) {
    Write-Output "No completed epoch recorded in $Run"
    return
}
$rows = @(Import-Csv -LiteralPath $csv | Where-Object { $_.'metrics/mAP50-95(B)' -ne '' })
if ($rows.Count -eq 0) { return }
$latest = $rows[-1]
$best = $rows | Sort-Object -Property { [double]$_.'metrics/mAP50-95(B)' } -Descending | Select-Object -First 1
$yaml = Join-Path $Run 'args.yaml'
if (Test-Path -LiteralPath $yaml) {
    $config = Get-Content -LiteralPath $yaml -Raw
    if ($config -notmatch '(?m)^epochs:\s*(\d+)') { throw "Epoch count missing in $yaml" }
    $epochs = [int]$Matches[1]
    $seconds = [double]$latest.time
} else {
    $epochs = (Get-Content -LiteralPath (Join-Path $Run 'args.json') -Raw | ConvertFrom-Json).epochs
    $seconds = if ($rows[0].PSObject.Properties.Name -contains 'seconds') {
        ($rows | Measure-Object -Property seconds -Sum).Sum
    } else { $null }
}
$average = $remaining = $null
if ($null -ne $seconds) {
    $average = [math]::Round($seconds / $rows.Count, 1)
    $remaining = [math]::Round(($epochs - [int]$latest.epoch) * $seconds / $rows.Count / 60, 1)
}
[PSCustomObject]@{
    Run = $Run
    LastRecord = (Get-Item -LiteralPath $csv).LastWriteTime
    CompletedEpochs = [int]$latest.epoch
    PlannedEpochs = $epochs
    BestDetectionEpoch = [int]$best.epoch
    BestMap50_95 = [double]$best.'metrics/mAP50-95(B)'
    LastMap50_95 = [double]$latest.'metrics/mAP50-95(B)'
    SecondsPerEpoch = $average
    MinutesToPlannedEpochs = $remaining
}
