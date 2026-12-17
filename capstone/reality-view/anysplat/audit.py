"""Frozen full-split synchronous audit; preserve per-class failures and source images."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import torch
from runtime import load_base,SHA
from adapter import inject,load_adapter
from samples import Samples,pair,device
from train import reference,predict_quiet,objective,picture,atomic_json

torch.set_num_threads(2)


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--adapter',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--split',choices=['validation','test'],default='validation')
    ap.add_argument('--calibrated',action='store_true',default=None)
    ap.add_argument('--stable-fusion',action='store_true',default=None)
    ap.add_argument('--metric-depth-unit',type=float)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    samples=Samples(args.manifest);ck=torch.load(args.adapter,weights_only=False,map_location='cpu')
    assert ck['base_sha']==SHA
    model=load_base();inject(model,ck['rank']);model=model.cuda().eval();load_adapter(model,ck['adapter'])
    policy=ck.get('input_policy',{})
    calibrated=policy.get('measured_camera_geometry',False) if args.calibrated is None else args.calibrated
    stable=policy.get('stable_voxel_fusion',False) if args.stable_fusion is None else args.stable_fusion
    if policy and (calibrated!=policy['measured_camera_geometry'] or stable!=policy['stable_voxel_fusion']):
        raise ValueError('Checkpoint input policy cannot be silently overridden')
    model.measured_camera_geometry=calibrated;model.stable_voxel_fusion=stable
    unit=policy.get('metric_depth_unit') if args.metric_depth_unit is None else args.metric_depth_unit
    if policy and unit!=policy.get('metric_depth_unit'):
        raise ValueError('Metric depth policy cannot be silently overridden; create an explicit derived experiment artifact')
    model.metric_depth_unit=unit
    rows=[r for r in samples.rows if r['split']==args.split];records=[];worst={};sums=defaultdict(list)
    for ri,row in enumerate(rows):
        for cam in range(6):
            sample=device(pair(row,cam));valid=sample['depth'].isfinite()&(sample['kind']>0)
            if int(valid.sum())<64:
                records.append(dict(clip=row['clip'],frame=row['frame'],cam=cam,skipped='fewer than 64 supported depths'));continue
            base=reference(model,sample);pred=predict_quiet(model,sample)
            _,bmetrics=objective(base,sample,base);_,metrics=objective(pred,sample,base)
            records.append(dict(clip=row['clip'],frame=row['frame'],cam=cam,base=bmetrics,after=metrics))
            for k,v in metrics.items():
                sums[k].append((bmetrics[k],v))
                if k.endswith('_l1') and k in ('road_l1','vehicle_l1','motorcycle_l1','pedestrian_l1','marking_l1'):
                    delta=v-bmetrics[k]
                    if k not in worst or delta>worst[k]['delta']:
                        worst[k]=dict(clip=row['clip'],frame=row['frame'],cam=cam,delta=delta,base=bmetrics[k],after=v)
                        picture(args.out/f'worst-{k}.png',sample,base,pred,f'{k} worst paired delta; {row["clip"]} f{row["frame"]} c{cam}; observed-view only')
        print(f'{ri+1}/{len(rows)} {args.split} windows',flush=True)
    summary={k:dict(n=len(v),base=sum(a for a,b in v)/len(v),after=sum(b for a,b in v)/len(v),
                    worse=None if k=='sensor_scale' else sum(b<a if k.endswith('_coverage') else b>a for a,b in v),
                    delta=sum(b-a for a,b in v)/len(v)) for k,v in sums.items()}
    result=dict(split=args.split,adapter=str(args.adapter),source_step=ck['step'],measured_camera_geometry=calibrated,stable_voxel_fusion=stable,metric_depth_unit=unit,windows=len(rows),
                view_pairs=len(records),summary=summary,worst=worst,cases=records,
                protocol='Frozen official versus shared LoRA, same synchronous RGB pair, target masks and LiDAR. Both views observed. Six pairs overlap and are correlated; not heldout-view/temporal quality.')
    atomic_json(result,args.out/'audit.json');print(json.dumps(dict(summary=summary,worst=worst)),flush=True)


if __name__=='__main__':main()
