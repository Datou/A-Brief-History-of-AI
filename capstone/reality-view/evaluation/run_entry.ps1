param(
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Name='garden1',
    [int]$Seed=552819,
    [ValidateSet('left','right')][string]$Side='right',
    [string]$Python="$env:LOCALAPPDATA/Programs/Python/Python312/python.exe",
    [string]$Reference,
    [int]$Port=5189,
    [switch]$Benchmark
)
$ErrorActionPreference='Stop'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$env:PYTHONUTF8='1'
$env:RV_PORT=$Port
if(!$env:RV_DATA){$env:RV_DATA=[IO.Path]::GetFullPath("$PSScriptRoot/../../../out/check")}
$base="$env:RV_DATA/shared-rv"
$run="$base/aisle/$Name"
function Invoke-EntryPython([string]$Script,[string[]]$Params) {
    & $Python -B "$PSScriptRoot/$Script" @Params
    if($LASTEXITCODE){throw "$Script failed"}
}
$server=$null
try {
    foreach($file in 'rv.pt','unified/hero.bin','unified/geometry640_raster.dll'){
        if(!(Test-Path -LiteralPath "$base/$file")){throw "Missing shared RV prerequisite $base/$file"}
    }
    if(!(Test-Path -LiteralPath $run)){
        if(!(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)){
            $env:CAPTURE_NO_HMR='1'
            $work=Resolve-Path "$PSScriptRoot/../../../_audit/jev"
            $server=Start-Process node -ArgumentList 'node_modules/vite/bin/vite.js','--host','127.0.0.1','--port',$Port,'--strictPort' -WorkingDirectory $work -WindowStyle Hidden -PassThru
            Start-Sleep -Seconds 3
            if($server.HasExited){throw 'Simulator startup failed'}
        }
        Invoke-EntryPython entry_drive.py @('--name',$Name,'--layout','landscape','--seed',$Seed,'--side',$Side)
    }
    if(!(Test-Path -LiteralPath "$run/result.json") -or !(Test-Path -LiteralPath "$run/004-rgb.png")){
        throw 'Incomplete or plain run. Use another run name.'
    }
    $meta=Get-Content -Raw -LiteralPath "$run/index.json" | ConvertFrom-Json
    $score=Get-Content -Raw -LiteralPath "$run/result.json" | ConvertFrom-Json
    if($meta.seed -ne $Seed -or !$score.stopped -or $score.crash -or $score.last -ne 'parked' -or
        (($score.center -lt 0) -ne ($Side -eq 'right'))){throw 'Recording does not match the requested run'}
    Invoke-EntryPython entry_movie.py @('--name',$Name,'--common')
    Invoke-EntryPython entry_movie.py @('--name',$Name,'--environment')
    Invoke-EntryPython entry_score.py @('--name',$Name)
    if($Reference){Invoke-EntryPython compare_fv.py @('--reference',$Reference,'--run',"$run/environment")}
    if($Benchmark){Invoke-EntryPython entry_bench.py @('--name',$Name)}
} finally {
    if($server -and !$server.HasExited){$server.Kill()}
}

