# _smoke/run-v5.ps1 — data/v5 采集（沿用 v4 那套：每个 (seed, world) 一次调用，receiver 每次 /start 前重启）。
# 与 v4 的两处差别：
#   1) 行人要能评：pd-9105 / pd-9106 两个 seed 的 4 个分片改用 **pe-** 前缀（进 test），pd-9101..9104 进 train；
#   2) 交通密度/大车由同事改过，采集前已核对冻结哈希（见 v5-freeze.json）。
# receiver 拒绝覆盖已存在的 index.json -> 每次 start 前重启它；已存在的分片直接跳过。
$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$root = 'D:\brilliant\capstone\bev-poc'
Set-Location $root
$log = Join-Path $root '_smoke\v5-collect.log'
$runs = @()
foreach ($s in 9001,9002,9003,9004,9005,9006,9007,9008) { foreach ($t in 'city','town') { $runs += @{ out="data/v5/tr-$s"; seeds="$s"; types=$t; frames=75; mode='traffic'; step=8 } } }
foreach ($s in 9101,9102,9103,9104) { foreach ($t in 'city','town') { $runs += @{ out="data/v5/pd-$s"; seeds="$s"; types=$t; frames=75; mode='ped'; step=8 } } }
foreach ($s in 9105,9106) { foreach ($t in 'city','town') { $runs += @{ out="data/v5/pe-$s"; seeds="$s"; types=$t; frames=75; mode='ped'; step=8 } } }
foreach ($t in 'city','town') {
  $runs += @{ out="data/v5/va-9301"; seeds='9301'; types=$t; frames=40; mode='natural'; step=18 }
  $runs += @{ out="data/v5/te-9401"; seeds='9401'; types=$t; frames=40; mode='natural'; step=18 }
  $runs += @{ out="data/v5/tt-9501"; seeds='9501'; types=$t; frames=40; mode='traffic'; step=9 }
}
$runs += @{ out="data/v5/hw-9601"; seeds='9601'; types='highway'; frames=90; mode='natural'; step=8 }
"=== v5 采集开始 $(Get-Date -Format 'HH:mm:ss') 共 $($runs.Count) 个分片 ===" | Out-File -Encoding utf8 $log
$i = 0; $total = 0; $t0 = Get-Date
$env:PORT = '8768'
foreach ($r in $runs) {
  $i++
  $dir = "$($r.out)-$($r.types)"
  if (Test-Path (Join-Path $root "$dir/index.json")) { "[$i/$($runs.Count)] SKIP $dir 已存在" | Out-File -Append -Encoding utf8 $log; continue }
  $recv = Start-Process -FilePath 'node' -ArgumentList 'recv-fusion.mjs' -WorkingDirectory $root -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root "_smoke\v5recv-$i.out") -RedirectStandardError (Join-Path $root "_smoke\v5recv-$i.err")
  Start-Sleep -Milliseconds 1500
  $args = @("--out=$($r.out)", "--seeds=$($r.seeds)", "--types=$($r.types)", "--frames=$($r.frames)", "--mode=$($r.mode)", "--step=$($r.step)", "--recv=http://127.0.0.1:8768")
  $out = & node run-fusion2.mjs @args 2>&1 | Out-String
  try { Stop-Process -Id $recv.Id -Force -ErrorAction SilentlyContinue } catch {}
  $w = 0; if ($out -match '"written":\s*(\d+)') { $w = [int]$Matches[1] }
  $box = 0; if ($out -match '"boxFrames":\s*(\d+)') { $box = [int]$Matches[1] }
  $warn = ''; if ($out -match '"gpuWarn":\s*"([^"]*)"') { $warn = $Matches[1] }
  $total += $w
  "[$i/$($runs.Count)] $dir written=$w box=$box total=$total $(Get-Date -Format 'HH:mm:ss')$(if($warn){" WARN:$warn"})" | Out-File -Append -Encoding utf8 $log
}
"=== 结束 $(Get-Date -Format 'HH:mm:ss') 总计 $total 帧，耗时 $([int]((Get-Date)-$t0).TotalSeconds)s ===" | Out-File -Append -Encoding utf8 $log
Get-Content $log -Tail 45
