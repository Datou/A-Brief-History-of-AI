param([string]$OutputRoot='D:/brilliant/out/check/scene-v2',[int]$Vite=5189)
$ErrorActionPreference='Stop'
$code=Resolve-Path "$PSScriptRoot/../../bev-poc"
$logs=New-Item -ItemType Directory -Force "$OutputRoot/logs"
$env:PORT=8796
$env:RECV_ALLOWED_ORIGINS="http://127.0.0.1:$Vite"
$server=Start-Process node -ArgumentList "$code/recv-clip.mjs" -WorkingDirectory $logs.FullName -WindowStyle Hidden -PassThru
try {
    $runner="$OutputRoot/capture.mjs"
    (Get-Content "$code/run-reality.mjs" -Raw).Replace('http://localhost:5173',$env:RECV_ALLOWED_ORIGINS) | Set-Content $runner -Encoding utf8NoBOM
    Start-Sleep -Seconds 1
    if ($server.HasExited) {throw 'Local receiver unavailable'}
    foreach($n in 0,1,2) {
        $seed=294301+$n
        $kind=if($n -eq 1){'town'}else{'city'}
        $plan="$HOME/.codex/data/reality-geometry640-20261227/prior/plan-$(290271+$n).json"
        if(Test-Path "$logs/blind-$seed-$kind/index.json"){continue}
        node $runner --clips --coverage --controlled --out=blind "--seeds=$seed" "--types=$kind" --clipSec=16 --hz=5 --recv=http://127.0.0.1:8796 --angle=swiftshader "--coveragePlan=$plan"
        if($LASTEXITCODE){throw "Capture error $seed"}
    }
} finally {if(!$server.HasExited){$server.Kill()}}
