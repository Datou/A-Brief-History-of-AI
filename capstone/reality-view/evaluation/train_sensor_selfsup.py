"""Self-supervised SceneStudent adaptation using only RGB, LiDAR and CAN.

The loss has no geometry640 target.  It uses later sensor observations for
photometric/depth consistency, camera-dropout consistency, and a small prior
that keeps the measured geometric fit stable while it learns residuals.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from scene_train import SceneStudent
from sensor_selfsup import photometric_consistency, temporal_consistency


def load_rows(root, split):
    idx = json.loads((root/'index.json').read_text())
    groups=[{x['clip'] for x in idx[s]} for s in ('train','val','test')]
    if idx['version']!='sensor-capture-selfsup-v2' or not all(groups[:2]) or sum(map(len,groups))!=len(set.union(*groups)):
        raise ValueError('Rebuild cache with disjoint train/val/test clips')
    rows=[torch.load(root/x['file'],map_location='cpu',weights_only=True) for x in idx[split]]
    for row,x in zip(rows,idx[split]):
        if (row['meta']['clip']!=x['clip'] or row['target_delta'].shape!=(len(row['bx']),13)
            or row['matched'].shape!=(len(row['bx']),) or not torch.isfinite(row['target_delta']).all()):
            raise ValueError(x)
    return rows


def road_tensor(x, device):
    return x.to(device).permute(2, 0, 1).float()[None] / 255.


def loss_for(model, row, device):
    bx, rx = row['bx'].to(device), row['rx'].to(device)
    road_in = road_tensor(row['road_in'], device)
    road_target = road_tensor(row['road_target'], device)
    # Student geometry sees the same sensor packet twice with independent
    # dropout.  This is a temporal/camera consistency signal, not a label.
    b1, r1, color1, line1 = model(bx, rx, road_in)
    dropped = road_in.clone()
    keep = (torch.rand_like(dropped[:, :1]) > .12).float()
    dropped[:, :4] *= keep
    dropped[:, 7:8] *= keep
    b2, r2, color2, line2 = model(bx, rx, dropped)
    terms = []
    consistency_terms = []
    if row['bx'].shape[0]:
        terms.append(b1[:, :13].square().mean())
        consistency_terms.append(temporal_consistency(b1, b2))
        # Object-level cross-frame LiDAR geometry.  target_delta is made from
        # two consecutive sensor-only fits, never from a simulator label.
        mask=row['matched'].to(device)
        if mask.any():
            terms.append(.8*(b1[mask,2:5]-row['target_delta'].to(device)[mask,2:5]).abs().mean())
    if row['rx'].shape[0]:
        terms.append(r1[:, :6].square().mean())
        consistency_terms.append(temporal_consistency(r1, r2))
    geom = .04 * torch.stack(terms).sum() if terms else road_in.new_zeros(())
    consistency = .20 * torch.stack(consistency_terms).sum() if consistency_terms else road_in.new_zeros(())
    target_seen = road_target[:, 3:4]
    input_seen = road_in[:, 3:4]
    newly_seen = target_seen * (1 - input_seen)
    rgb = photometric_consistency(color1, road_target[:, :3], newly_seen)
    # All measured RGB returns remain a valid signal, with lower weight when
    # already present in the input so the network learns to fill gaps.
    rgb = rgb + .25 * photometric_consistency(color1, road_target[:, :3], target_seen)
    lane_target = road_target[:, 7:8]
    lane = (F.binary_cross_entropy_with_logits(line1, lane_target, reduction='none')
            * target_seen).mean()
    road_aug = .15 * temporal_consistency(color1, color2)
    return geom + consistency + 4 * rgb + .3 * lane + road_aug, dict(
        geom=float(geom.detach()), consistency=float(consistency.detach()),
        rgb=float(rgb.detach()), lane=float(lane.detach()),
        newly_seen=float(newly_seen.mean().detach()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, default=Path('D:/brilliant/out/check/scene-v2/sensor_selfsup'))
    ap.add_argument('--out', type=Path, default=Path('D:/brilliant/out/check/scene-v2/sensor_selfsup_model'))
    ap.add_argument('--steps', type=int, default=240)
    ap.add_argument('--init', type=Path)
    ap.add_argument('--no-init', action='store_true', help='start from random weights')
    args = ap.parse_args()
    torch.manual_seed(294300)
    np.random.seed(294300)
    torch.set_num_threads(3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train, val = load_rows(args.cache, 'train'), load_rows(args.cache, 'val')
    model = SceneStudent().to(device)
    init_used = False
    if not args.no_init and args.init is not None:
        ck = torch.load(args.init, map_location=device, weights_only=True)
        model.load_state_dict(ck['weights'], strict=True)
        init_used = True
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=2e-5)
    args.out.mkdir(parents=True, exist_ok=True)
    best = float('inf'); log=[]; tic=time.perf_counter()
    for step in range(1, args.steps+1):
        model.train(); row=train[np.random.randint(len(train))]
        loss, parts=loss_for(model,row,device)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step(); sched.step()
        if step == 1 or step % 40 == 0:
            model.eval()
            with torch.no_grad():
                vals=[loss_for(model,x,device)[0].item() for x in val]
            rec=dict(step=step, train=float(loss.detach()), val=float(np.mean(vals)),
                     parts=parts, seconds=time.perf_counter()-tic)
            print(rec, flush=True); log.append(rec)
            ck=dict(weights=model.state_dict(), step=step, device=str(device),
                    init_teacher_checkpoint=init_used, objective='sensor_rgb_lidar_can_selfsup',
                    train_files=[x['meta'] for x in train], val_files=[x['meta'] for x in val])
            torch.save(ck,args.out/'latest.pt')
            if rec['val'] < best:
                best=rec['val']; torch.save(ck,args.out/'best.pt')
    (args.out/'train_log.json').write_text(json.dumps(log,indent=2))
    print('DONE',dict(best=best,device=str(device),init_teacher_checkpoint=init_used),flush=True)


if __name__ == '__main__':
    main()
