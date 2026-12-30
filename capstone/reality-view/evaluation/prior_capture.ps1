$ErrorActionPreference = 'Stop'
$base = "$HOME/.codex/data/reality-geometry640-20261227/prior"
# Start Vite on localhost:5173 and recv-clip.mjs with PORT=8778 in prior/logs.
$sets = @(
    @{seed=290271;kind='city';models=@('SUV','Taxi','Delivery Flat','Sedan')},
    @{seed=290272;kind='town';models=@('Compact','Police Sedan','Pickup','Hatchback')},
    @{seed=290273;kind='city';models=@('Limousine','Van','Sports','Truck')}
)
foreach($s in $sets) {
    $plan = "$base/plan-$($s.seed).json"
    $s.models | ForEach-Object { @{kind='vehicle'; model=$_; missing_bins=@()} } |
        ConvertTo-Json -Depth 5 | Set-Content -Path $plan -Encoding utf8NoBOM
    node "$PSScriptRoot/../../bev-poc/run-reality.mjs" --clips --coverage --controlled --out=novel "--seeds=$($s.seed)" "--types=$($s.kind)" --clipSec=16 --hz=5 --recv=http://127.0.0.1:8778 --angle=swiftshader "--coveragePlan=$plan"
    if ($LASTEXITCODE -ne 0) { throw 'Capture failed' }
}
