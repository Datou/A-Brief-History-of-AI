param([string]$Root="$PSScriptRoot/../../../out/check/shared-rv",[int]$Vite=5189)
$ErrorActionPreference="Stop"
$dir=New-Item -ItemType Directory -Path "$Root/unified" -Force
$env:RV_PORT=$Vite
$tools=& "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if(!$tools){throw "MSVC x64 required"}
Push-Location $dir.FullName
try {
    & cmd.exe /d /c "call `"$tools\VC\Auxiliary\Build\vcvars64.bat`" && cl /nologo /O2 /std:c++17 /EHsc /LD `"$PSScriptRoot\geometry640_raster.cpp`""
    if($LASTEXITCODE){throw "Raster build failed"}
    node "$PSScriptRoot/export_hero.mjs" "$($dir.FullName)/hero.bin"
    if($LASTEXITCODE){throw "Hero export failed"}
} finally {Pop-Location}
