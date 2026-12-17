"""Verified resumable downloads, isolated from the user's HF cache."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request as http

root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
repo=sys.argv[2] if len(sys.argv)>2 else 'nvidia/difix'
def get(url):
    for attempt in range(8):
        try:return http.urlopen(url,timeout=60).read()
        except Exception:
            if attempt==7:raise
            time.sleep(1)
items=json.loads(get(f'https://huggingface.co/api/models/{repo}/tree/main?recursive=true'))
commit=json.loads(get(f'https://huggingface.co/api/models/{repo}'))['sha']
(root/'download-manifest.json').write_text(json.dumps(dict(repo=repo,commit=commit,files=items),indent=2))
jobs=[];chunk=16*1024**2
for a in items:
    if a['type']!='file':continue
    path=a['path'];dest=root/path;dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size==a['size']:continue
    if a['size']<2*1024**2:
        dest.write_bytes(get(f'https://huggingface.co/{repo}/resolve/{commit}/{path}'))
        continue
    for start in range(0,a['size'],chunk):jobs.append((a,start,min(start+chunk,a['size'])))

def part(job):
    a,start,end=job;dest=root/(a['path']+f'.part-{start}');size=end-start
    if dest.exists() and dest.stat().st_size==size:return
    temp=dest.with_suffix(dest.suffix+'.incomplete')
    for retry in range(20):
        offset=temp.stat().st_size if temp.exists() else 0
        if offset==size:temp.replace(dest);return
        host='hf-mirror.com' if retry%2==0 else 'huggingface.co'
        begin=start+offset
        url=f'https://{host}/{repo}/resolve/{commit}/{a["path"]}?download=true&part={begin}&try={retry}'
        try:
            req=http.Request(url,headers={'Range':f'bytes={begin}-{end-1}'})
            with http.urlopen(req,timeout=90) as r:
                assert r.status==206 and r.headers.get('Content-Range','').startswith(f'bytes {begin}-'),str(r.headers)
                with temp.open('ab') as f:
                    while data:=r.read(256*1024):f.write(data)
            assert temp.stat().st_size==size,(temp.stat().st_size,size)
            temp.replace(dest);return
        except Exception as e:
            print('RETRY',a['path'],start,retry,str(e)[:100],flush=True);time.sleep(1)
    raise RuntimeError(job)

t=time.monotonic()
with cf.ThreadPoolExecutor(max_workers=24) as pool:
    for i,_ in enumerate(pool.map(part,jobs)):
        if i%8==0:print('PARTS',i+1,len(jobs),'seconds',round(time.monotonic()-t),flush=True)
for a in items:
    dest=root/a['path']
    if a['type']!='file' or dest.exists():continue
    h=hashlib.sha256();temp=dest.with_suffix(dest.suffix+'.joining')
    with temp.open('wb') as f:
        for start in range(0,a['size'],chunk):
            p=root/(a['path']+f'.part-{start}');data=p.read_bytes();h.update(data);f.write(data)
    assert temp.stat().st_size==a['size']
    expected=a.get('lfs',{}).get('oid')
    assert not expected or h.hexdigest()==expected,(a['path'],h.hexdigest(),expected)
    temp.replace(dest)
    # Only remove parts whose fully joined file has passed length/hash checks.
    for start in range(0,a['size'],chunk):(root/(a['path']+f'.part-{start}')).unlink()
    print('VERIFIED',a['path'],h.hexdigest(),flush=True)
print('READY',flush=True)
