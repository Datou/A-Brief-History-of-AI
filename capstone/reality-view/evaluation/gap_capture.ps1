# PowerShell 7. Vite localhost:5173, recv-clip.mjs root "$base/gaps/logs" port 8778.
param([ValidateSet('initial','hold')][string]$Split='hold')
$ErrorActionPreference='Stop'
$base="$HOME/.codex/data/reality-geometry640-20261227"
if($Split -eq 'initial'){
    $tag='gap'
    $start=291001
    $plans=@(290272,290273,290271,290272)
} else {
    $tag='hold'
    $start=292001
    $plans=@(290273,290271,290272)
}
for($j=0;$j -lt $plans.Count;$j++){
    $seed=$start+$j
    $kind=if ($j%2){'town'}else{'city'}
    $plan="$base/prior/plan-$($plans[$j]).json"
    if(!(Test-Path -LiteralPath $plan)){throw "Missing control plan $plan"}
    if(Test-Path -LiteralPath "$base/gaps/logs/$tag-$seed-$kind/index.json"){continue}
    node "$PSScriptRoot/../../bev-poc/run-reality.mjs" --clips --coverage --controlled "--out=$tag" "--seeds=$seed" "--types=$kind" --clipSec=16 --hz=5 --recv=http://127.0.0.1:8778 --angle=swiftshader "--coveragePlan=$plan"
    if($LASTEXITCODE -ne 0){throw "Capture failed $seed"}
}
