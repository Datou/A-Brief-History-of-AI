[Console]::OutputEncoding=[Text.Encoding]::UTF8
$root = 'D:\brilliant\capstone\bev-poc'
Set-Location $root
$log = Join-Path $root '_smoke\v4-collect.log'
$runs = @()
foreach ($s in 9001,9002,9003,9004,9005,9006,9007,9008) { foreach ($t in 'city','town') { $runs += @{ out="data/v4/tr-$s"; seeds="$s"; types=$t; frames=75; mode='traffic'; step=8 } } }
foreach ($s in 9101,9102,9103,9104) { foreach ($t in 'city','town') { $runs += @{ out="data/v4/pd-$s"; seeds="$s"; types=$t; frames=75; mode='ped'; step=8 } } }
foreach ($t in 'city','town') {
  $runs += @{ out="data/v4/va-9301"; seeds='9301'; types=$t; frames=40; mode='natural'; step=18 }
  $runs += @{ out="data/v4/te-9401"; seeds='9401'; types=$t; frames=40; mode='natural'; step=18 }
  $runs += @{ out="data/v4/tt-9501"; seeds='9501'; types=$t; frames=40; mode='traffic'; step=9 }
}
$runs += @{ out="data/v4/hw-9601"; seeds='9601'; types='highway'; frames=90; mode='natural'; step=8 }
"=== v4 采集开始 $(Get-Date -Format 'HH:mm:ss') 共 $($runs.Count) 个分片 ===" | Out-File -Encoding utf8 $log
$i = 0; $total = 0; $t0 = Get-Date
$env:PORT = '8767'
foreach ($r in $runs) {
  $i++
  $dir = "$($r.out)-$($r.types)"
  if (Test-Path (Join-Path $root "$dir/index.json")) { "[$i/$($runs.Count)] SKIP $dir 已存在" | Out-File -Append -Encoding utf8 $log; continue }
  $recv = Start-Process -FilePath 'node' -ArgumentList 'recv-fusion.mjs' -WorkingDirectory $root -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root "_smoke\recv-$i.out") -RedirectStandardError (Join-Path $root "_smoke\recv-$i.err")
  Start-Sleep -Milliseconds 1500
  $args = @("--out=$($r.out)", "--seeds=$($r.seeds)", "--types=$($r.types)", "--frames=$($r.frames)", "--mode=$($r.mode)", "--step=$($r.step)", "--recv=http://127.0.0.1:8767")
  $out = & node run-fusion2.mjs @args 2>&1 | Out-String
  try { Stop-Process -Id $recv.Id -Force -ErrorAction SilentlyContinue } catch {}
  $w = 0; if ($out -match '"written":\s*(\d+)') { $w = [int]$Matches[1] }
  $gpu = 0; if ($out -match '"gpuFrames":\s*(\d+)') { $gpu = [int]$Matches[1] }
  $box = 0; if ($out -match '"boxFrames":\s*(\d+)') { $box = [int]$Matches[1] }
  $err = ''; if ($out -match '"gpuWarn":\s*"([^"]*)"') { $err = $Matches[1] }
  $total += $w
  "[$i/$($runs.Count)] $dir  written=$w gpu=$gpu box=$box total=$total $(Get-Date -Format 'HH:mm:ss') $(if($err){"WARN:$err"})" | Out-File -Append -Encoding utf8 $log
}
"=== 结束 $(Get-Date -Format 'HH:mm:ss') 总计 $total 帧，耗时 $([int]((Get-Date)-$t0).TotalSeconds)s ===" | Out-File -Append -Encoding utf8 $log
Get-Content $log -Tail 40
