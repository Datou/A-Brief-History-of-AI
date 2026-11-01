[Console]::OutputEncoding=[Text.Encoding]::UTF8
$root='D:\brilliant\capstone\bev-poc'; Set-Location $root
$log = Join-Path $root '_smoke\v4-retry.log'
$runs = @(
 @{ out="data/v4/tr-9003"; seeds='9003'; types='town'; frames=75; mode='traffic'; step=8 },
 @{ out="data/v4/tr-9004"; seeds='9004'; types='city'; frames=75; mode='traffic'; step=8 },
 @{ out="data/v4/te-9401"; seeds='9401'; types='town'; frames=40; mode='natural'; step=18 }
)
$env:PORT='8767'
$i=0
foreach ($r in $runs) {
  $i++
  $dir = "$($r.out)-$($r.types)"
  if (Test-Path (Join-Path $root "$dir/index.json")) { "[$i] SKIP $dir" | Out-File -Append -Encoding utf8 $log; continue }
  Remove-Item -Recurse -Force (Join-Path $root $dir) -ErrorAction SilentlyContinue
  $recv = Start-Process -FilePath 'node' -ArgumentList 'recv-fusion.mjs' -WorkingDirectory $root -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root "_smoke\r-$i.out") -RedirectStandardError (Join-Path $root "_smoke\r-$i.err")
  Start-Sleep -Milliseconds 1500
  $args = @("--out=$($r.out)", "--seeds=$($r.seeds)", "--types=$($r.types)", "--frames=$($r.frames)", "--mode=$($r.mode)", "--step=$($r.step)", "--recv=http://127.0.0.1:8767")
  $out = & node run-fusion2.mjs @args 2>&1 | Out-String
  try { Stop-Process -Id $recv.Id -Force -ErrorAction SilentlyContinue } catch {}
  $w=0; if ($out -match '"written":\s*(\d+)') { $w=[int]$Matches[1] }
  $err=''; if ($out -match '"gpuWarn":\s*"([^"]*)"') { $err=$Matches[1] }
  $pe=''; if ($out -match '\[pageerror\]\s*(.+)') { $pe=$Matches[1].Substring(0,[Math]::Min(120,$Matches[1].Length)) }
  "[$i] $dir written=$w $(if($err){"gpuWarn=$err"}) $(if($pe){"pageerror=$pe"})" | Out-File -Append -Encoding utf8 $log
}
Get-Content $log -Tail 6
