# _smoke/run-variants.ps1 — 推理优化项逐项跑（同一批 200 帧、同一 ckpt、同一份 IoU 口径）
# 用法：pwsh -File _smoke/run-variants.ps1 -Ckpt model/bev10.pt
param([string]$Ckpt = "model/bev10.pt")
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$py = 'C:\Users\doggi\AppData\Local\Programs\Python\Python312\python.exe'
Set-Location 'D:\brilliant\capstone\bev-poc'
$variants = @(
  @{ label='v-base';        args=@() },
  @{ label='v-fp16-auto';   args=@('--env','BEV_FP16=autocast') },
  @{ label='v-fp16-half';   args=@('--env','BEV_FP16=half') },
  @{ label='v-az512';       args=@('--env','BEV_AZ=512') },
  @{ label='v-threads4';    args=@('--env','BEV_THREADS=4') },
  @{ label='v-az512-fp16';  args=@('--env','BEV_AZ=512','--env','BEV_FP16=autocast') }
)
$port = 8840
foreach ($v in $variants) {
  $port++
  $log = "_smoke\var-$($v.label).log"
  $a = @('check-latency.py','--ckpt',$Ckpt,'--port',"$port",'--dir','data/v4','--frames','200',
         '--label',$v.label) + $v.args
  & $py @a 2>&1 | Tee-Object -FilePath $log | Select-String -Pattern '端到端往返|串行吞吐|逐类 IoU|mIoU|decode|pillar |prep |forward|post |occ_gate|total|推理开关|结果已存'
}
