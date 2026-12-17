"""Run the upstream ORV pipeline with a sensor-log adapter and a fixed query camera."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import yaml


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',required=True);ap.add_argument('--clip',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--refine',action='store_true');ap.add_argument('--completion',action='store_true');ap.add_argument('--ticks',type=int,default=10)
    ap.add_argument('--no-depth',action='store_true')
    ap.add_argument('--profile',choices=['light','full'],default='light')
    ap.add_argument('--rgb-far',action='store_true',help='ablation: permit AI depth beyond 100 m')
    ap.add_argument('--keep-sparse',action='store_true',help='diagnostic: disable fixed metric density filter')
    ap.add_argument('--live-far',action='store_true',help='upstream verified current-RGB far-field projection')
    ap.add_argument('--single-observation',action='store_true',help='diagnostic: expose voxels seen once')
    ap.add_argument('--adaptive-map',action='store_true',help='upstream footprint-based multiscale voxel fusion')
    ap.add_argument('--prefix-poses',help='sensor-only pose graph; publish ENDPOINT only, never earlier outputs')
    ap.add_argument('--large-depth',action='store_true',help='official Large/1036 depth instead of Small/518')
    ap.add_argument('--trace-stages',action='store_true')
    ap.add_argument('--rgb-surfaces',help='prefix-only, independently RGB-verified static surfaces')
    ap.add_argument('--stable-objects',action=argparse.BooleanOptionalAction,default=True)
    ap.add_argument('--merge-fragments',action=argparse.BooleanOptionalAction,default=False,help='experimental observed-fragment ownership repair')
    ap.add_argument('--prefix-tracks',action='store_true',help='sensor prefix refinement; endpoint reconstruction only')
    ap.add_argument('--max-static',type=int,default=2500000,help='explicit static-map memory cap')
    ap.add_argument('--rgb-anchors',help='experimental RGB triangulation calibration; endpoint-only')
    ap.add_argument('--own-stationary',action='store_true',help='experimental: keep stopped detected actors in object memory')
    args=ap.parse_args();repo=Path(args.repo).resolve();out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(repo));sys.path.insert(0,str(Path(__file__).parent))
    from sensor_log import SensorLog,A,load_stream
    os.environ['ORV_STABLE_OBJECTS']='1' if args.stable_objects else '0'
    os.environ['ORV_MERGE_FRAGMENTS']='1' if args.merge_fragments else '0'
    os.environ['ORV_PREFIX_TRACKS']='1' if args.prefix_tracks else '0'
    assert not args.prefix_tracks or args.prefix_poses,'Prefix tracks require an explicit endpoint pose prefix'
    if args.prefix_poses:os.environ['ORV_PREFIX_POSES']=str(Path(args.prefix_poses).resolve())
    else:os.environ.pop('ORV_PREFIX_POSES',None)
    from rv.data import harness
    harness.AV2Log=SensorLog
    os.environ['RV_NO_CUDA_KERNELS']='1' # native Windows PyTorch fallback; no algorithm replacement
    os.environ['RV_GPU_MEM_FRAC']='0.68';os.environ['RV_THERMAL']='0';os.environ['RV_CPU_THREADS']='4'
    spec=importlib.util.spec_from_file_location('upstream_orv',repo/'scripts/run_live.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if args.refine:
        import huggingface_hub
        download=huggingface_hub.snapshot_download
        huggingface_hub.snapshot_download=lambda model,*a,**kw: str(repo.parent/'models/difix') if model=='nvidia/difix' else download(model,*a,**kw)
        from rv.generator import difix_refiner
        base_refiner=difix_refiner.DifixRefiner
        class NativeRefiner(base_refiner):
            def __init__(self,*a,**kw):
                super().__init__(*a,fast=False,**kw) # no Triton/torch.compile on native Windows
        difix_refiner.DifixRefiner=NativeRefiner
    import logging
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    cv2.destroyAllWindows=lambda:None # headless OpenCV build; no GUI was opened
    source_class=module.LidarOracleSource
    source_holder={}
    rgb_depth=None
    if args.rgb_anchors:
        assert args.prefix_poses
        from rgb_depth import RGBDepth
        rgb_depth=RGBDepth(args.rgb_anchors,args.clip,args.prefix_poses,args.ticks-1)
    surfaces=None;surface_meta=None
    if args.rgb_surfaces:
        surfaces=dict(np.load(args.rgb_surfaces));meta=json.loads(str(surfaces['metadata']))
        assert Path(meta['clip']).resolve()==Path(args.clip).resolve() and meta['input_max_frame']==args.ticks-1
        assert args.prefix_poses and Path(meta['pose_file']).resolve()==Path(args.prefix_poses).resolve()
        assert meta['pose_sha256']==hashlib.sha256(Path(args.prefix_poses).read_bytes()).hexdigest(),'Stale RGB geometry cache'
        surface_meta=meta
    class CalibratedSource(source_class):
        def _moving_boxes(self,ts_l,T_we):
            if args.own_stationary:
                # Object ownership must survive a stop. The upstream default
                # writes a never-moving car into static background geometry.
                ann=self.h.recent_annotations(1)
                if ann and ann[0][0]==ts_l:self._ever_moved.update(ann[0][1].track_uuid.values)
            return super()._moving_boxes(ts_l,T_we)
        def __init__(self,h,device,*a,**kw):
            super().__init__(h,device,*a,**kw)
            source_holder['source']=self
            self.lidar_h=h._log.stream.clip.lidar['mountHeight']
            fov=h._log.stream.clip.lidar.get('verticalFovDeg',45.)
            self.lidar_top_deg=max(fov) if isinstance(fov,list) else fov/2
            if self.fusion is not None:
                fuse=self.fusion.fuse
                def measured_fuse(disp,lidar,*a,**kw):
                    dense=fuse(disp,lidar,*a,**kw)
                    if rgb_depth is not None:dense=rgb_depth.calibrate(disp,dense,lidar,clock['frame'])
                    if clock['frame']==args.ticks-1:
                        np.savez(out/'fusion-diagnostic.npz',disp=disp.detach().cpu().numpy(),
                            lidar=lidar.detach().cpu().numpy(),dense=dense.detach().cpu().numpy())
                    return dense
                self.fusion.fuse=measured_fuse
        def _camera_gaussians(self,fs):
            result=super()._camera_gaussians(fs)
            if fs.tick_idx==args.ticks-1:
                np.savez(out/'source-diagnostic.npz',**{k:v.detach().cpu().numpy() for k,v in self.last_views.items() if torch.is_tensor(v)},
                    xyz=result[0].detach().cpu().numpy(),rgb=result[1].detach().cpu().numpy(),box=result[3].detach().cpu().numpy())
            return result
        def update(self,fs):
            if args.trace_stages and fs.tick_idx==args.ticks-1:
                from trace_stages import GeometryTrace
                result=GeometryTrace(source_class,out/'stages').call(super().update,fs)
            else:result=super().update(fs)
            if surfaces is not None and fs.tick_idx==args.ticks-1:
                from rv.splat.stream_map import Gaussians
                uv=surfaces['uv'];ci=surfaces['ci'].astype(int);sky=self.last_views['sky'].detach().cpu().numpy()
                y=(uv[:,1]/self.stride).astype(int).clip(0,sky.shape[1]-1);x=(uv[:,0]/self.stride).astype(int).clip(0,sky.shape[2]-1)
                keep=~sky[ci,y,x]
                if surface_meta.get('additional_rgb_capture'):
                    # Extra RGB is a far-field layer; do not replace the proven
                    # near road/vehicle reconstruction or widen its LiDAR input.
                    ego=matrix(*self.h._log.stream.state(fs.tick_idx)['pose'])[:2,3]
                    keep&=np.linalg.norm(surfaces['xyz'][:,:2]-ego,axis=1)>self.h._log.stream.clip.lidar['range']
                self.map_ref.set_transient(Gaussians(*[torch.as_tensor(surfaces[k][keep],device=self.dev,dtype=torch.float32) for k in ('xyz','rgb','radius')]))
            return result
    module.LidarOracleSource=CalibratedSource
    from causal_data import CausalClip,matrix
    from chase import camera
    stream=load_stream(args.clip,args.prefix_poses);c2e,K,camera_spec=camera()
    if args.prefix_poses:assert len(stream.index['frames'])==args.ticks,'Endpoint cutoff must equal input prefix length'
    # Keep the original CAN-derived query path fixed for the pose-only control.
    # Corrected geometry is compared to exactly the same frozen 3D reference.
    query_stream=CausalClip(args.clip) if args.prefix_poses else stream
    # Query was determined at anchor 5 by CAN. Geometry at each later timestamp
    # is causal CURRENT-frame reconstruction, not the old four-frame forecast.
    anchor=5;T0=matrix(*query_stream.state(anchor)['pose']);record=stream.index['frames'][anchor]
    query={}
    for f in range(args.ticks):
        current=matrix(*stream.state(f)['pose']);desired=matrix(*query_stream.state(f)['pose'])@c2e
        if anchor<f<10:
            dt=stream.index['frames'][f]['t']-record['t'];speed=record['can']['speed'];angle=record['can']['yawRate']*dt
            from causal_data import matrix as se2
            desired=T0@se2(-np.sin(angle/2)*speed*dt,np.cos(angle/2)*speed*dt,angle)@c2e
        query[f]=np.linalg.inv(current@A.T)@desired
    clock={'frame':0};original_build=harness.ReplayHarness._build
    def build(self,idx,dropped):
        clock['frame']=idx;return original_build(self,idx,dropped)
    harness.ReplayHarness._build=build
    original_camera=module.OrbitCamera
    class MatchedCamera(original_camera):
        def T_ego_cam(self):return query[clock['frame']].copy()
    module.OrbitCamera=MatchedCamera
    module.intrinsics_from_fov=lambda w,h,f:K.astype(np.float64).copy()
    module.build_ego_car=lambda **kw:dict(xyz=np.empty((0,3),np.float32),rgb=np.empty((0,3),np.float32),radius=np.empty(0,np.float32))
    def compose(fs,bgr,hud,layout):
        if not args.prefix_poses or fs.tick_idx==args.ticks-1:
            cv2.imwrite(str(out/f'orv-{fs.tick_idx:05d}.png'),bgr)
            (out/f'hud-{fs.tick_idx:05d}.json').write_text(json.dumps(hud))
        if fs.tick_idx==args.ticks-1:
            gm=source_holder['source'].map_ref
            np.savez(out/'map-gates.npz',xyz=gm.static.xyz.detach().cpu().numpy(),n_obs=gm.n_obs.detach().cpu().numpy(),
                visible=gm._visible_mask().detach().cpu().numpy(),
                **{k:v.detach().cpu().numpy() for k,v in gm.debug_gates().items()})
        return bgr
    module.compose=compose
    original_render=module.render
    saved=set()
    def render(xyz,rgb,radius,K,T_cw,w,h,**kw):
        f=clock['frame']
        capture=f not in saved and (f==args.ticks-1 or (not args.prefix_poses and f in (6,7,8,9)))
        if capture:
            saved.add(f) # later calls render mover masks only, not the full scene
            np.savez(out/f'gaussians-{f:05d}.npz',xyz=xyz.detach().cpu().numpy(),rgb=rgb.detach().cpu().numpy(),
                radius=radius.detach().cpu().numpy(),K=K.detach().cpu().numpy(),T_cw=T_cw.detach().cpu().numpy())
        rendered=original_render(xyz,rgb,radius,K,T_cw,w,h,**kw)
        if capture:
            cv2.imwrite(str(out/f'raw-{f:05d}.png'),(rendered.rgb.clamp(0,1).detach().cpu().numpy()[:,:,::-1]*255).round().astype(np.uint8))
        return rendered
    module.render=render
    cfg=yaml.safe_load((repo/f'configs/reality_view_av2{"_light" if args.profile=="light" else ""}.yaml').read_text())
    cfg['depth_fusion']=None if args.no_depth else str(repo.parent/f'models/depth-{"large" if args.large_depth else "small"}')
    cfg['depth_fusion_long_side']=1036 if args.large_depth else 518
    assert args.max_static>0
    cfg.update(log_path=str(Path(args.clip).resolve()),max_ticks=args.ticks,render_w=640,render_h=360,ego_car='basic',max_static=args.max_static,
        vehicle_completion=args.completion,refine='difix' if args.refine else None,refine_wh=[640,384],max_radius_px=8,
        max_range_m=120.,map_range_m=150.,rate_hz=None,snapshot_every_s=100.)
    if args.rgb_far:cfg.update(far_ai_drop_m=0.,max_range_m=220.,map_range_m=260.)
    if args.keep_sparse:cfg.update(min_neighbors=0,clean_render=False)
    if args.single_observation:cfg.update(min_show=1)
    if args.adaptive_map:cfg.update(map_lod=True)
    if args.live_far:cfg.update(live_far_field=True,far_field_walls=True,far_field_verify=True)
    path=out/'config.yaml';path.write_text(yaml.safe_dump(cfg))
    module.make_run_dir=lambda name,cfg:out
    # CPython Windows does not expose SIGUSR1; keep every other upstream step.
    import faulthandler
    import signal
    if not hasattr(signal,'SIGUSR1'):
        signal.SIGUSR1=0;faulthandler.register=lambda *a,**kw:None
    sys.argv=['run_live.py','--config',str(path),'--headless','--no_record','--save_world',str(out/'world')]
    if not args.prefix_poses:sys.argv+=['--dump',str(out/'dump')]
    module.main()
    if rgb_depth is not None:(out/'rgb-anchor-calibration.json').write_text(json.dumps(rgb_depth.rows,indent=2))
    (out/'cuda-memory.json').write_text(json.dumps(dict(peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
        peak_reserved_gb=torch.cuda.max_memory_reserved()/1e9)))
    (out/'protocol.json').write_text(json.dumps(dict(project='Open Reality View',camera=camera_spec,inputs='RGB/LiDAR/CAN; causal sensor-derived proposals, no simulator truth',
        task='endpoint-only reconstruction; context poses revised using prefix, not earlier streaming predictions' if args.prefix_poses else 'current-frame causal reconstruction with all six current cameras; not matched-input forecasting',
        prefix_pose_file=args.prefix_poses,profile=args.profile,depth_model='Large/1036' if args.large_depth else 'Small/518',
        rgb_surface_file=args.rgb_surfaces,
        additional_rgb_capture=None if surface_meta is None else surface_meta.get('additional_rgb_capture'),
        stable_objects=args.stable_objects,
        merge_fragments=args.merge_fragments,
        prefix_tracks=args.prefix_tracks,
        rgb_anchors=args.rgb_anchors,
        own_stationary=args.own_stationary,
        completion_template=args.completion,refine=args.refine,rgb_far_ablation=args.rgb_far,
        keep_sparse_diagnostic=args.keep_sparse,single_observation_diagnostic=args.single_observation,adaptive_map=args.adaptive_map,
        live_far_field=args.live_far,windows_torch_fallback=True),indent=2))


if __name__=='__main__':main()
