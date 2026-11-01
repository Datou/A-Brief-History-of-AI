# _smoke/wait-freeze.ps1 — 等交通配置冻结：每 20s 检查一次，最多 40 分钟。
# 冻结时记录 traffic-freeze.json 的 SHA256 + 五个 JS 文件的 SHA256（采集结束后要复核）。
# 退出码：0 = 已冻结（可以开始采集）；2 = 超时（**不要自己开跑**）。
$ErrorActionPreference = 'Stop'
$root = 'D:\brilliant\capstone\bev-poc'
$flag = 'D:\brilliant\_scratch\traffic-freeze.json'
$out  = Join-Path $root '_smoke\v5-freeze.json'
$files = @('world.js','simulation.js','sensors.js','scene.js','main.js')
$jsdir = 'D:\brilliant\_audit\jev\src'
$deadline = (Get-Date).AddMinutes(40)
$log = Join-Path $root '_smoke\v5-wait.log'
"等待 $flag（最多 40 分钟），开始 $(Get-Date -Format 'HH:mm:ss')" | Out-File -Encoding utf8 $log
while ((Get-Date) -lt $deadline) {
  if (Test-Path $flag) {
    $j = $null
    try { $j = Get-Content $flag -Raw -Encoding utf8 | ConvertFrom-Json } catch { $j = $null }
    if ($j -and $j.frozen -eq $true) {
      $hashes = @{}
      foreach ($f in $files) { $hashes[$f] = (Get-FileHash (Join-Path $jsdir $f) -Algorithm SHA256).Hash }
      $rec = [ordered]@{
        detectedAt   = (Get-Date).ToString('s')
        flagPath     = $flag
        flagSha256   = (Get-FileHash $flag -Algorithm SHA256).Hash
        flagContent  = $j
        jsSha256     = $hashes
      }
      $rec | ConvertTo-Json -Depth 6 | Out-File -Encoding utf8 $out
      "已冻结 $(Get-Date -Format 'HH:mm:ss') -> $out" | Out-File -Append -Encoding utf8 $log
      Get-Content $out -Raw
      exit 0
    }
  }
  Start-Sleep -Seconds 20
}
"超时未冻结 $(Get-Date -Format 'HH:mm:ss')" | Out-File -Append -Encoding utf8 $log
exit 2
