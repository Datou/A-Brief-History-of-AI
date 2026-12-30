# Requires local 12/18 proxy caches and logs. Start the local simulator for missing renders.
param(
    [string]$Python = 'C:/Users/doggi/AppData/Local/Programs/Python/Python312/python.exe',
    [string]$Work = 'C:/Users/doggi/.codex/data/reality-video8-gate-20261227',
    [string]$Proxy = "$PSScriptRoot/../../../out/check/reality-video8-proxy-20261218",
    [string]$Output = "$Work/reproduction"
)
$ErrorActionPreference = 'Stop'

function Invoke-CleanEightPython {
    param([string]$Script, [string[]]$Options)
    & $Python -B -u "$PSScriptRoot/$Script.py" --proxy $Proxy --work $Work @Options
    if ($LASTEXITCODE -ne 0) { throw "$Script failed ($LASTEXITCODE)" }
}

foreach ($split in 'train','validation','extra','orbit','orbit-train','unseen-yaw') {
    Invoke-CleanEightPython audit_clean8 @('--split', $split)
}
Invoke-CleanEightPython clean8_memory @()
$evalSplits = @('--split','validation','extra','orbit')
Invoke-CleanEightPython train_clean8_gate @('--out', $Output)
Invoke-CleanEightPython evaluate_clean8_gate (@('--out', $Output) + $evalSplits)
Invoke-CleanEightPython evaluate_clean8_gate @('--out', $Output, '--split', 'orbit', '--local-ablation')
$train = @('--mixed', '--steps', '2000')
Invoke-CleanEightPython train_clean8_gate ($train + @('--out', "$Output/mixed"))
Invoke-CleanEightPython evaluate_clean8_gate (@('--out', "$Output/mixed") + $evalSplits)

foreach ($experiment in 'repeats','regional','memory') {
    $runs = @()
    $opts = $train + @('--direct-only')
    if ($experiment -ne 'repeats') { $opts += '--regional' }
    if ($experiment -eq 'memory') { $opts += '--memory' }
    foreach ($seed in 20261227,20261228,20261229) {
        if ($experiment -eq 'repeats' -and $seed -eq 20261227) {
            $runs += "$Output/mixed"
            continue
        }
        $prefix = if ($experiment -eq 'repeats') { 'seed' } else { $experiment }
        $run = "$Output/$prefix-$seed"
        Invoke-CleanEightPython train_clean8_gate ($opts + @('--seed', "$seed", '--out', $run))
        $runs += $run
    }
    Invoke-CleanEightPython evaluate_direct_seeds (@('--out', "$Output/$experiment", '--images', '--runs') + $runs)
    if ($experiment -eq 'memory') {
        Invoke-CleanEightPython clean8_memory @('--limit')
        Invoke-CleanEightPython evaluate_direct_seeds (@('--out', "$Output/limited", '--limit', '--images', '--runs') + $runs)
    }
}
