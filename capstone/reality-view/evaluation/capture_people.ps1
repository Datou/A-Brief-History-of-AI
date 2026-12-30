param([string]$OutputRoot='D:/brilliant/out/check/shared-rv',[int]$Vite=5189,[switch]$Motion,[switch]$Crossing)
$ErrorActionPreference='Stop'
$code=Resolve-Path "$PSScriptRoot/../../bev-poc"
$folder=New-Item -ItemType Directory -Force "$OutputRoot/people"
$env:PORT=8798
$env:RV_PORT=$Vite
$env:RECV_ALLOWED_ORIGINS="http://127.0.0.1:$Vite"
$server=Start-Process node -ArgumentList "$code/recv-clip.mjs" -WorkingDirectory $folder.FullName -WindowStyle Hidden -PassThru
try {
    Start-Sleep -Seconds 1
    if ($server.HasExited) {throw 'Local receiver unavailable'}
    if($Crossing){node "$PSScriptRoot/crossing.mjs"}elseif($Motion){node "$PSScriptRoot/shared_motion.mjs"}else{node "$PSScriptRoot/shared_people.mjs"}
    if ($LASTEXITCODE) {throw 'Pedestrian fixture failed'}
} finally {if(!$server.HasExited){$server.Kill()}}

