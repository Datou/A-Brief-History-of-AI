param(
  [string]$Python="$env:LOCALAPPDATA/Programs/Python/Python312/python.exe",
  [string]$DataRoot="$PSScriptRoot/../../../out/check",
  [int]$Vite=5189,
  [switch]$DisplayOnly,
  [switch]$Stream
)
$ErrorActionPreference='Stop'
$work=Resolve-Path "$PSScriptRoot/../../../_audit/jev"
$env:RV_DATA=[IO.Path]::GetFullPath($DataRoot)
$env:RV_PORT=$Vite
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$env:PYTHONUTF8='1'
$server=$null
function Invoke-SharedRVTask([string]$File) {
    & $Python -B "$PSScriptRoot/$File"
    if($LASTEXITCODE){throw "$File exited with $LASTEXITCODE"}
}
try {
  if(!(Get-NetTCPConnection -LocalPort $Vite -State Listen -ErrorAction SilentlyContinue)){
    $server=Start-Process node -ArgumentList 'node_modules/vite/bin/vite.js','--host','127.0.0.1','--port',$Vite,'--strictPort' -WorkingDirectory $work -WindowStyle Hidden -PassThru
    Start-Sleep -Seconds 3
    if($server.HasExited){throw 'Could not start Vite'}
  }
  $null=Invoke-WebRequest "http://127.0.0.1:$Vite/capture.html" -TimeoutSec 10
  if(!$DisplayOnly){
    & "$PSScriptRoot/sensor_capture.ps1" -OutputRoot "$env:RV_DATA/sensor-v3" -Vite $Vite
    & "$PSScriptRoot/capture_v4.ps1" -OutputRoot "$env:RV_DATA/sensor-v4" -Vite $Vite
    & "$PSScriptRoot/capture_shared.ps1" -OutputRoot "$env:RV_DATA/shared-rv" -Vite $Vite
    foreach($task in 'shared_data.py','shared_train.py','shared_eval.py','shared_score.py'){ Invoke-SharedRVTask $task }
  }
  & "$PSScriptRoot/capture_people.ps1" -OutputRoot "$env:RV_DATA/shared-rv" -Vite $Vite
  foreach($task in 'shared_display.py','shared_sweep.py','shared_audit.py','shared_people.py','shared_report.py'){ Invoke-SharedRVTask $task }
  Invoke-SharedRVTask 'test_shared_display.py'
  Invoke-SharedRVTask 'shared_layer_test.py'
  node "$PSScriptRoot/shared_reveal.mjs" "$env:RV_DATA/shared-rv"
  if($LASTEXITCODE){throw 'Building visibility replay failed'}
  Invoke-SharedRVTask 'shared_reveal_score.py'
  node "$PSScriptRoot/test_shared_viewer.mjs" "$env:RV_DATA/shared-rv"
  if($LASTEXITCODE){throw 'Viewer validation failed'}
  Invoke-SharedRVTask 'bench_shared_fast.py'
  & $Python -B "$PSScriptRoot/shared_live.py" --smoke
  if($LASTEXITCODE){throw 'Live view regression failed'}
  if($Stream){
    $root="$env:RV_DATA/shared-rv"
    & "$PSScriptRoot/capture_people.ps1" -OutputRoot $root -Vite $Vite -Motion
    foreach($task in 'stream_eval.py','stream_score.py','stream_speed.py','wall_review.py'){
      Invoke-SharedRVTask $task
    }
    node "$PSScriptRoot/test_wall_review.mjs" $root
    if($LASTEXITCODE){throw 'Wall review validation failed'}
    & $Python -B "$PSScriptRoot/stream_replay.py" --clip "$root/people/stress-457905-city" --video "$root/stream/road.mp4"
    if($LASTEXITCODE){throw 'Road replay export failed'}
  }
} finally { if($server -and !$server.HasExited){$server.Kill()} }
