"""Fixed driving sequences. Only acquisition and evaluation may access simulator sidecars."""
import hashlib, json, os, subprocess
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=Path(os.getenv('RV_DATA', HERE.parents[2]/'out/check')).resolve()
OUT=BASE/'shared-rv'
TIMES=(18,36,55,71)
LAGS=(4,2,0)
ANGLES=(-32,12,37)
TRAIN=(305401,305402,305403,305404,305405,318501,318502)
VAL=(318503,318504)
TEST=(436701,436702,436703)
LIGHTS=('day','night')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def input_digest(d,training):
    index=d/'index.json'
    meta=json.loads(index.read_text())
    h=hashlib.sha256(index.read_bytes())
    times=sorted({t-l for t in TIMES for l in LAGS+((-1,) if training else ())})
    for root in (d,OUT/'night-input'/d.name/'night'):
        for t in times:
            paths=meta['frames'][t]['imgs']
            assert len(paths)==6
            for p in paths:
                h.update(hashlib.sha256((root/p).read_bytes()).digest())
    return h.hexdigest()

def split():
    ids=TRAIN+VAL+TEST
    if len(set(ids))!=len(ids): raise ValueError('Overlapping splits')
    result={}
    for i in ids:
        root=OUT if i in TEST else BASE/('sensor-v3' if i<318500 else 'sensor-v4')
        [d]=(root/'logs').glob(f'*-{i}-*')
        meta=json.loads((d/'index.json').read_text())
        assert meta['seed']==i and len(meta['frames'])>max(TIMES)+1
        result[i]=d
    signatures=[digest(d/'ranges.bin') for d in result.values()]
    assert len(set(signatures))==len(ids),'duplicated recordings'
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'split.json').write_text(json.dumps(dict(train=TRAIN,val=VAL,test=TEST,frames=TIMES,
        history=LAGS,yaws=ANGLES,ranges=dict(zip(ids,signatures))),indent=2))
    return result

def replay(d,lighting,yaw=None):
    from geometry640_reference import ego, orbit_camera
    sensor=yaw is None
    folder=OUT/('night-input' if sensor else 'evaluation')/d.name/lighting
    if not sensor: folder/=str(yaw)
    src=json.loads((d/'index.json').read_text())
    cov=json.loads((d/'_coverage.json').read_text())
    frames=[dict(idx=f['idx'],t=f['t'],ego=f['ego'],pedestrians=None,
        traffic=[dict(v,type=v['cls']) for v in f['vehicles']]) for f in cov['frames']]
    P,K,_=orbit_camera(yaw or 0)
    times=sorted({t-l for t in TIMES for l in (*LAGS,-1)}) if sensor else TIMES
    items=[]
    for t in times:
        f=frames[t]
        assert abs(f['t']-src['frames'][t]['t'])<1e-5
        q=np.linalg.inv(ego(frames[0]['ego']))@ego(f['ego'])@P
        items.append(dict(frame=t,t=f['t'],audit=f,previous_audit=frames[t-1],c2world0=q.tolist()))
    plan=dict(evaluation_only=True,sensor_capture_only=sensor,trace_source_labels=True,
        trace_instances=True,lighting=lighting,policy=cov['catalog']['policy'],seed=src['seed'],
        type=src['type'],clipSec=src['clipSec'],initial_ego=frames[0]['ego'],
        ego_samples=[f['ego'] for f in frames],hz=src['hz'],first_t=frames[0]['t'],
        width=640,height=360,K=K.tolist(),frames=items,calib=src['calib'] if sensor else [])
    folder.mkdir(exist_ok=True,parents=True)
    script=HERE/'render_ego_probe.mjs'
    stamp=folder/'complete'
    fp=folder/'plan.json'
    fp.write_text(json.dumps(plan))
    signature=digest(fp)+digest(script)
    if not stamp.exists() or stamp.read_text()!=signature:
        subprocess.run(['node',script,'--port='+os.getenv('RV_PORT','5189'),f'--plan={fp}',f'--out={folder}'],
                       check=True,stdout=subprocess.DEVNULL)
        if not sensor:
            assert [x['frame'] for x in json.loads((folder/'render-checks.json').read_text())['checks']]==list(times)
        stamp.write_text(signature)
    print(d.name,lighting,yaw,flush=True)
    return folder

if __name__=='__main__':
    for d in split().values(): replay(d,'night')
