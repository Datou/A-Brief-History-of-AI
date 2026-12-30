param(
  [string]$Python="$env:LOCALAPPDATA/Programs/Python/Python312/python.exe",
  [string]$DataRoot="$PSScriptRoot/../../../out/check",
  [int]$Vite=5189,
  [switch]$ReplayOnly
)
$ErrorActionPreference='Stop'
$env:RV_DATA=[IO.Path]::GetFullPath($DataRoot)
$env:RV_PORT=$Vite
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$env:PYTHONUTF8='1'
$root="$env:RV_DATA/shared-rv"
$server=$null
function Invoke-DriveViewStep([string]$ScriptName,[string[]]$Options) {
    & $Python -B "$PSScriptRoot/$ScriptName" @Options
    if($LASTEXITCODE){throw "$ScriptName failed with $LASTEXITCODE"}
}
try {
    if(!(Test-Path -LiteralPath "$root/rv.pt")){throw 'Missing rv.pt. First run run_shared.ps1 with the same DataRoot.'}
    if(!$ReplayOnly){
        if(!(Get-NetTCPConnection -LocalPort $Vite -State Listen -ErrorAction SilentlyContinue)){
            $work=Resolve-Path "$PSScriptRoot/../../../_audit/jev"
            $env:CAPTURE_NO_HMR='1'
            $server=Start-Process node -ArgumentList 'node_modules/vite/bin/vite.js','--host','127.0.0.1','--port',$Vite,'--strictPort' -WorkingDirectory $work -WindowStyle Hidden -PassThru
            Start-Sleep -Seconds 3
            if($server.HasExited){throw 'Could not start Vite'}
        }
        if(Test-Path -LiteralPath "$root/unified/blind.json"){
            Invoke-DriveViewStep 'drive_review.py' @('--resume')
        }else{
            & "$PSScriptRoot/prepare_drive_view.ps1" -Root $root -Vite $Vite
            & "$PSScriptRoot/capture_people.ps1" -OutputRoot $root -Vite $Vite -Crossing
            Invoke-DriveViewStep 'drive_review.py' @('--blind')
        }
    }
    Invoke-DriveViewStep 'test_drive_view.py'
    Invoke-DriveViewStep 'drive_replay.py' @('--video',"$root/unified/crossing.mp4")
}finally{if($server -and !$server.HasExited){$server.Kill()}}
