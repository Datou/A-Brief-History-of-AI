param(
  [string]$Python="$env:LOCALAPPDATA/Programs/Python/Python312/python.exe",
  [string]$DataRoot="$PSScriptRoot/../../../out/check",
  [string]$Name='test2',
  [int]$Vite=5189
)
$ErrorActionPreference='Stop'
if($Name -notmatch '^[A-Za-z0-9_-]+$'){throw 'Use a simple run name'}
$env:RV_DATA=[IO.Path]::GetFullPath($DataRoot)
$env:RV_PORT=$Vite
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$env:PYTHONUTF8='1'
$root="$env:RV_DATA/shared-rv"
$server=$null
try{
    if(!(Test-Path -LiteralPath "$root/rv.pt")){throw 'Run run_shared.ps1 with this DataRoot to generate rv.pt first'}
    if(!(Test-Path -LiteralPath "$root/parking/$Name/complete.json")){
        if(Test-Path -LiteralPath "$root/parking/$Name"){throw 'Incomplete run. Use a new Name to preserve it.'}
        if(!(Get-NetTCPConnection -LocalPort $Vite -State Listen -ErrorAction SilentlyContinue)){
            $env:CAPTURE_NO_HMR='1'
            $work=Resolve-Path "$PSScriptRoot/../../../_audit/jev"
            $server=Start-Process node -ArgumentList 'node_modules/vite/bin/vite.js','--host','127.0.0.1','--port',$Vite,'--strictPort' -WorkingDirectory $work -WindowStyle Hidden -PassThru
            Start-Sleep -Seconds 3
            if($server.HasExited){throw 'Could not start simulator'}
        }
        if(!(Test-Path "$root/unified/hero.bin") -or !(Test-Path "$root/unified/geometry640_raster.dll")){
            & "$PSScriptRoot/prepare_drive_view.ps1" -Root $root -Vite $Vite
        }
        & $Python -B "$PSScriptRoot/parking_run.py" --name $Name
        if($LASTEXITCODE){throw 'Closed-loop simulation failed'}
    }
    if(!(Test-Path -LiteralPath "$root/parking/$Name/bench.json")){
        & $Python -B "$PSScriptRoot/parking_bench.py" $Name
        if($LASTEXITCODE){throw 'Timing failed'}
    }
    if(!(Test-Path -LiteralPath "$root/parking/$Name/paced.json")){
        & $Python -B "$PSScriptRoot/parking_bench.py" $Name --paced
        if($LASTEXITCODE){throw 'Paced timing failed'}
    }
    & $Python -B "$PSScriptRoot/parking_report.py" $Name
    if($LASTEXITCODE){throw 'Scoring failed'}
    node "$PSScriptRoot/test_parking_report.mjs" "$root/parking/$Name"
    if($LASTEXITCODE){throw 'Gallery check failed'}
}finally{if($server -and !$server.HasExited){$server.Kill()}}


