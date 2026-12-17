"""Download exactly the public log selected by the upstream run_demo.sh."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
import xml.etree.ElementTree as E

import requests

root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
prefix='datasets/av2/sensor/val/d5fa4d54-74ba-369c-a758-636441ad7f07/'
host='https://argoverse.s3.amazonaws.com/';ns={'s':'http://s3.amazonaws.com/doc/2006-03-01/'}
items=[];token=None
while True:
    q={'list-type':'2','prefix':prefix}
    if token:q['continuation-token']=token
    response=requests.get(host,params=q,timeout=60);response.raise_for_status();x=E.fromstring(response.content)
    for a in x.findall('s:Contents',ns):
        key=a.find('s:Key',ns).text
        if 'stereo_front_' in key:continue # identical to upstream download helper default
        assert key.startswith(prefix)
        name=key[len(prefix):];assert '..' not in Path(name).parts
        items.append(dict(key=key,name=name,size=int(a.find('s:Size',ns).text),etag=a.find('s:ETag',ns).text.strip('"')))
    if x.find('s:IsTruncated',ns).text!='true':break
    token=x.find('s:NextContinuationToken',ns).text
(root/'download-manifest.json').write_text(json.dumps(items,indent=2))
print('FILES',len(items),'MB',sum(a['size'] for a in items)/1e6,flush=True)
local=threading.local()
def download(a):
    dest=root/a['name'];dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size==a['size']:return
    if not hasattr(local,'session'):local.session=requests.Session()
    for attempt in range(8):
        try:
            with local.session.get(host+a['key'],timeout=60) as r:
                r.raise_for_status();data=r.content
            assert len(data)==a['size']
            if '-' not in a['etag']:assert hashlib.md5(data).hexdigest()==a['etag']
            temp=dest.with_suffix(dest.suffix+'.partial');temp.write_bytes(data);temp.replace(dest);return
        except Exception as error:
            print('RETRY',a['name'],attempt,str(error)[:90],flush=True)
            if attempt==7:raise
            time.sleep(1)
with cf.ThreadPoolExecutor(max_workers=24) as pool:
    for i,_ in enumerate(pool.map(download,items)):
        if i%100==0:print('DONE',i+1,len(items),flush=True)
print('READY',flush=True)
