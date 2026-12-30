param([string]$OutputRoot='D:/brilliant/out/check/sensor-v3',[int]$Vite=5189)
$ErrorActionPreference='Stop'
$code=Resolve-Path "$PSScriptRoot/../../bev-poc"
$logs=New-Item -ItemType Directory -Force "$OutputRoot/logs"
$env:PORT=8797
$env:RECV_ALLOWED_ORIGINS="http://127.0.0.1:$Vite"
$server=Start-Process node -ArgumentList "$code/recv-clip.mjs" -WorkingDirectory $logs.FullName -WindowStyle Hidden -PassThru
try {
    $runner="$OutputRoot/capture.mjs"
    (Get-Content "$code/run-reality.mjs" -Raw).Replace('http://localhost:5173',$env:RECV_ALLOWED_ORIGINS) | Set-Content $runner -Encoding utf8NoBOM
    Start-Sleep -Seconds 1
    if ($server.HasExited) {throw 'Local receiver unavailable'}
    foreach($n in 0,1,2,3,4) {
        $seed=305401+$n
        $kind=if($n -in 0,2,4){'town'}else{'city'}
        $tag=if($n -lt 2){'learn'}else{'unseen'}
        $plan="$OutputRoot/plan-$seed.json"
        $bike=@("Motorcycle","Scooter","Sport Motorcycle","Motorcycle","Scooter")[$n]
        $car=@("Compact","SUV","Sedan","Pickup","Taxi")[$n]
        @($car,$bike,"Hatchback",$bike) | ForEach-Object { @{kind="vehicle";model=$_;missing_bins=@()} } | ConvertTo-Json | Set-Content $plan -Encoding utf8NoBOM
        if(Test-Path "$logs/$tag-$seed-$kind/index.json"){continue}
        node $runner --clips --coverage --controlled "--out=$tag" "--seeds=$seed" "--types=$kind" --clipSec=16 --hz=5 --recv=http://127.0.0.1:8797 --angle=swiftshader "--coveragePlan=$plan"
        if($LASTEXITCODE){throw "Capture error $seed"}
    }
} finally {if(!$server.HasExited){$server.Kill()}}
