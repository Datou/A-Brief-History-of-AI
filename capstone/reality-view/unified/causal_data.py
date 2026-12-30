"""Prefix-only reconstruction inputs, separate from current/future supervision.

Default streaming inputs never consume offline full-clip poses/tracks. Optional
sensor-only prefix poses are for endpoint reconstruction: earlier context may
be revised, so callers must cap the prefix at the query and not publish earlier
outputs as streaming predictions. Frame-local detections remain sensor-derived.
"""
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from scipy.optimize import linear_sum_assignment

from data import Clip,CLASSES,ego_to_w0,project
from rgb_data import road_queries,actor_queries

VERSION='causal-prefix-rgb-v1'


def matrix(x,y,yaw):
    return ego_to_w0([x,y,yaw]).astype(np.float32)


def axial(angles):
    return .5*np.arctan2(np.sin(2*np.asarray(angles)).mean(),np.cos(2*np.asarray(angles)).mean())


def join_observed_fragments(current,tracks,times,frame,pose):
    """Join a split observation only when an established observed body explains it.

    Use the previous OBSERVED extent, not a completed car-size prior. This keeps
    adjacent queue vehicles from being swallowed by an inflated full-body box.
    """
    for t in sorted(tracks,key=lambda t:-len(t['obs'])):
        if t['cls']!='vehicle' or len(t['obs'])<3:continue
        last=t['obs'][-1];dt=times[frame]-times[last['frame']]
        centre=np.array([last['wx'],last['wy']])+t['velocity']*dt
        yaw=last['wyaw'];c,s=np.cos(yaw),np.sin(yaw);R=np.array([[c,-s],[s,c]])
        extent=np.array([last['l'],last['w']]);parts=[]
        for j,d in enumerate(current):
            if d['cls']!='vehicle':continue
            if d['h']>last['h']*1.25+.2:continue
            delta=d['wyaw']-yaw
            if abs(np.sin(delta))>np.sin(np.radians(10)):continue
            half=.5*np.array([abs(np.cos(delta))*d['l']+abs(np.sin(delta))*d['w'],
                               abs(np.sin(delta))*d['l']+abs(np.cos(delta))*d['w']])
            xy=(np.array([d['wx'],d['wy']])-centre)@R
            if d['l']<.75*extent[0] and (abs(xy)+half<extent*.65+.1).all():parts.append((j,xy-half,xy+half))
        if len(parts)<2:continue
        lo=np.min([p[1] for p in parts],axis=0);hi=np.max([p[2] for p in parts],axis=0)
        if not ((hi-lo<extent*1.3+.1).all() and np.linalg.norm((hi+lo)/2)<.5):continue
        # Do not consume a fragment closer to another established track.
        ambiguous=False
        for other in tracks:
            if other is t or other['cls']!='vehicle' or len(other['obs'])<3:continue
            o=other['obs'][-1];p=np.array([o['wx'],o['wy']])+other['velocity']*(times[frame]-times[o['frame']])
            if np.linalg.norm(p-centre)<np.linalg.norm(extent):ambiguous=True;break
        if ambiguous:continue
        ids={p[0] for p in parts};merged=dict(current[min(ids)]);world=centre+R@((hi+lo)/2)
        pc,ps=np.cos(pose[2]),np.sin(pose[2]);local=(world-pose[:2])@np.array([[pc,-ps],[ps,pc]])
        merged.update(wx=world[0],wy=world[1],wyaw=yaw,x=local[0],y=local[1],yaw=yaw-pose[2],
                      l=hi[0]-lo[0],w=hi[1]-lo[1],h=max(current[j]['h'] for j in ids),
                      npts=sum(current[j].get('npts',0) for j in ids),joined_fragments=len(ids))
        current=[d for j,d in enumerate(current) if j not in ids]+[merged]
    return current


class CausalClip:
    def __init__(self,path,index=None,detections=None,pose_prefix=None,stable_objects=False,merge_fragments=False):
        self.clip=Clip(str(path))
        self.index=self.clip.idx if index is None else index
        self.stable_objects=stable_objects
        self.merge_fragments=merge_fragments
        # Optional sensor-estimated poses for an ENDPOINT-only reconstruction.
        # Revisions of earlier context poses must not be called streaming output.
        self.pose_prefix=None if pose_prefix is None else np.asarray(pose_prefix,np.float64).copy()
        if self.pose_prefix is not None:
            assert self.pose_prefix.shape==(len(self.index['frames']),3) and np.isfinite(self.pose_prefix).all()
            assert np.allclose(self.pose_prefix[0],0.)
        # Only frame-local detector outputs are used from this file. In particular,
        # poses/tracks, RGB-review track IDs, seed/type and simulator sidecars are absent.
        self.detections=(json.loads((Path(path)/'autolabel.json').read_text())['detections']
                         if detections is None else detections)
        assert len(self.detections)>=len(self.index['frames'])
        self.states=[];self.tracks=[];self.next_id=0
        cal=self.clip.calib[0]
        assert all((c['w'],c['h'],c['fovY'])==(cal['w'],cal['h'],cal['fovY']) for c in self.clip.calib)
        focal=cal['h']*.5/np.tan(np.radians(cal['fovY'])*.5)
        self.K=np.array([[focal,0,cal['w']/2],[0,focal,cal['h']/2],[0,0,1]],np.float32)

    def state(self,frame):
        assert 0<=frame<len(self.index['frames'])
        while len(self.states)<=frame:
            i=len(self.states);record=self.index['frames'][i]
            pose=np.zeros(3)
            if self.pose_prefix is not None:
                pose=self.pose_prefix[i].copy()
            elif i:
                last=self.index['frames'][i-1]
                dt=record['t']-last['t'];assert 0<dt<1
                yaw=.5*(last['can']['yawRate']+record['can']['yawRate'])*dt
                distance=.5*(last['can']['speed']+record['can']['speed'])*dt
                pose=self.states[-1]['pose'].copy();middle=pose[2]+yaw/2
                pose+=np.array([-np.sin(middle)*distance,np.cos(middle)*distance,yaw])
            current=[]
            for d in self.detections[i]:
                if d['cls'] not in CLASSES:continue
                c,s=np.cos(pose[2]),np.sin(pose[2])
                current.append(dict(d,frame=i,wx=c*d['x']-s*d['y']+pose[0],
                                    wy=s*d['x']+c*d['y']+pose[1],wyaw=d['yaw']+pose[2]))
            active=[t for t in self.tracks if i-t['obs'][-1]['frame']<=4]
            if self.merge_fragments:
                current=join_observed_fragments(current,active,[f['t'] for f in self.index['frames']],i,pose)
            cost=np.full((len(active),len(current)),1e6)
            for a,t in enumerate(active):
                o=t['obs'][-1];dt=(record['t']-self.index['frames'][o['frame']]['t'])
                predicted=np.array([o['wx'],o['wy']])+t['velocity']*dt
                for b,d in enumerate(current):
                    if d['cls']!=t['cls']:continue
                    centre=np.array([d['wx'],d['wy']])
                    distance=np.linalg.norm(centre-predicted)
                    if distance<(3. if d['cls']=='vehicle' else 1.5):cost[a,b]=distance
            used=set()
            if cost.size:
                a,b=linear_sum_assignment(cost)
                for ta,db in zip(a,b):
                    if cost[ta,db]>=1e6:continue
                    t,d=active[ta],current[db];last=t['obs'][-1]
                    dt=record['t']-self.index['frames'][last['frame']]['t']
                    velocity=(np.array([d['wx'],d['wy']])-np.array([last['wx'],last['wy']]))/dt
                    t['velocity']=.6*t['velocity']+.4*velocity;t['obs'].append(d);used.add(db)
            for j,d in enumerate(current):
                if j in used:continue
                self.tracks.append(dict(id=self.next_id,cls=d['cls'],obs=[d],velocity=np.zeros(2)))
                self.next_id+=1
            actors=[]
            for t in self.tracks:
                last=t['obs'][-1]
                if i-last['frame']>3:continue
                obs=t['obs'];cls=t['cls'];recent=obs[-12:]
                lower={'vehicle':[3.6,1.6,.7],'motorcycle':[1.6,.55,.6],'pedestrian':[.4,.4,.9]}[cls]
                upper={'vehicle':[13.,2.8,4.2],'motorcycle':[2.8,1.1,2.2],'pedestrian':[1.2,1.2,2.3]}[cls]
                l,w,h=np.clip(np.percentile([[o['l'],o['w'],o['h']] for o in recent],90,axis=0),lower,upper)
                sides=[o for o in recent if o['l']>w+.4]
                yaw=axial([o['wyaw'] for o in sides or recent])
                reliable=len(sides)>=2
                velocity=t['velocity']
                if np.linalg.norm(velocity)>1. and len(obs)>=3:
                    heading=np.arctan2(velocity[1],velocity[0])
                    if not reliable:yaw=heading
                    elif np.cos(yaw-heading)<0:yaw+=np.pi
                    reliable=True
                if self.stable_objects:
                    # A cuboid has no observed front/back label. Keep its local
                    # frame continuous; changing it by pi preserves its footprint.
                    previous=t.get('yaw',yaw)
                    yaw+=np.pi*np.floor((previous-yaw)/np.pi+.5)
                    t['yaw']=yaw
                poses={}
                for o in obs[-4:]:
                    # Recompute near-face centre with PREFIX size, never future size.
                    center=np.array([o['wx'],o['wy']]);sensor_pose=pose if o['frame']==i else self.states[o['frame']]['pose']
                    sensor_T=matrix(*sensor_pose);sensor=sensor_T[:2,3]+sensor_T[:2,1]*self.clip.lidar['mountAhead']
                    oc,os=np.cos(o['wyaw']),np.sin(o['wyaw'])
                    corners=center+np.array([[a*o['l']/2*oc-b*o['w']/2*os,a*o['l']/2*os+b*o['w']/2*oc] for a in (-1,1) for b in (-1,1)])
                    for axis,size in [(np.array([np.cos(yaw),np.sin(yaw)]),l),(np.array([-np.sin(yaw),np.cos(yaw)]),w)]:
                        sight=sensor-center
                        if abs(sight@axis)<.5*np.linalg.norm(sight):continue
                        lo,hi=(corners@axis).min(),(corners@axis).max()
                        if hi-lo>=.9*size:continue
                        desired=lo+size/2 if abs(lo-sensor@axis)<abs(hi-sensor@axis) else hi-size/2
                        center+=(desired-center@axis)*axis
                    poses[o['frame']]=matrix(*center,yaw)
                anchor=poses[last['frame']].copy()
                anchor[:2,3]+=velocity*(record['t']-self.index['frames'][last['frame']]['t'])
                actors.append(dict(id=t['id'],kind=CLASSES[cls],dims=np.array([l,w,h],np.float32),
                                   poses=poses,transform=anchor,reliable=reliable,velocity=velocity.copy(),last_seen=last['frame']))
            # Deep snapshots prevent later track updates from mutating older inputs.
            self.states.append(dict(pose=pose.copy(),actors=copy.deepcopy(actors)))
        return self.states[frame]

    def points(self,frame,cutoff):
        assert frame<=cutoff,'Future LiDAR access'
        return self.clip.points(frame)

    def image(self,frame,cam,cutoff,holdout):
        assert frame<=cutoff and not (frame==cutoff and cam==holdout),'Target/future RGB access'
        return np.asarray(Image.open(self.clip.image_path(frame,cam)).convert('RGB')).copy()


def point_kinds(points,state):
    kinds=np.where(points[:,2]<.25,1,0).astype(np.int64)
    best=np.full(len(points),np.inf)
    for a in state['actors']:
        T=a['transform'];local=(points-T[:3,3])@T[:3,:3]
        inside=(abs(local[:,0])<a['dims'][0]/2+.1)&(abs(local[:,1])<a['dims'][1]/2+.1)&(local[:,2]>.15)&(local[:,2]<a['dims'][2]+.2)
        distance=local[:,:2].square().sum(-1) if torch.is_tensor(local) else (local[:,:2]**2).sum(-1)
        take=inside&(distance<best);kinds[take]=a['kind'];best[take]=distance[take]
    return kinds


def prepare(stream,frame,holdout,actor_resolution=20,*,external_view=False):
    """An external virtual camera has no corresponding onboard RGB to hold out."""
    assert frame>=1 and (holdout is None if external_view else 0<=holdout<6)
    state=stream.state(frame);ego=matrix(*state['pose']);actors=state['actors'];clip=stream.clip
    width,height=clip.calib[0]['w'],clip.calib[0]['h']
    transforms=np.stack([np.eye(4),ego,*[a['transform'] for a in actors]]).astype(np.float32)
    kinds=np.array([0,1,*[a['kind'] for a in actors]],np.int64)
    dims=np.array([[160,224,1],[160,224,1],*[a['dims'] for a in actors]],np.float32)
    points=stream.points(frame,frame);points=points[(points[:,3]>1)&(points[:,3]<150)]
    world_points=points[:,:3]@ego[:3,:3].T+ego[:3,3]
    labels=point_kinds(world_points,state)
    near=points[(points[:,2]<.25)&(points[:,2]>-.5),:3]
    fit=np.array([0.,0.,0.])
    if len(near)>=16:
        A=np.c_[near[:,:2],np.ones(len(near))];fit=np.linalg.lstsq(A,near[:,2],rcond=None)[0]
    xy,steps=road_queries()
    fy,fx=np.meshgrid(np.arange(-63.,160.,2.),np.arange(-79.,80.,2.),indexing='ij')
    far=np.c_[fx.ravel(),fy.ravel()];far=far[~((abs(far[:,0])<24)&(far[:,1]>-18)&(far[:,1]<48))]
    xy=np.concatenate([xy,far]);steps=np.r_[steps,np.full(len(far),2.)]
    anchors=[np.c_[xy,np.c_[xy,np.ones(len(xy))]@fit].astype(np.float32)]
    groups=[np.ones(len(xy),np.int64)];codes=[np.zeros(len(xy),np.int64)]
    scales=[np.c_[steps*.55,steps*.55,np.full(len(xy),.015)].astype(np.float32)]
    normals=[np.tile([0.,0.,1.],(len(xy),1)).astype(np.float32)]
    quats=[np.tile([1.,0.,0.,0.],(len(xy),1)).astype(np.float32)]
    template,normal,tangents,quat=actor_queries(actor_resolution)
    for g,a in enumerate(actors,2):
        anchors.append(template*a['dims']);groups.append(np.full(len(template),g,np.int64));codes.append(np.arange(1,len(template)+1))
        scales.append(np.concatenate([np.tile([a['dims'][axes[0]]/actor_resolution*.55,a['dims'][axes[1]]/actor_resolution*.55,.015],(actor_resolution**2,1)) for axes in tangents]).astype(np.float32))
        normals.append(normal);quats.append(quat)
    images=[];views=[];Ts=[];alive=[];source_inputs=[];input_colors=[]
    for f in [frame-1,frame]:
        pose=matrix(*stream.state(f)['pose'])
        for cam,cal in enumerate(clip.calib):
            if f==frame and cam==holdout:continue
            image=stream.image(f,cam,frame,holdout);images.append(image);input_colors.append(image[:height//5].reshape(-1,3))
            views.append(np.linalg.inv(pose@np.vstack([cal['c2e'],[0,0,0,1]])).astype(np.float32))
            sourceT=transforms.copy();live=np.ones(len(kinds),bool)
            for g,a in enumerate(actors,2):
                known=a['poses'].get(f)
                live[g]=known is not None and (a['reliable'] or f==frame)
                if known is not None:sourceT[g]=known
            Ts.append(sourceT);alive.append(live);source_inputs.append([f,cam])
    # Static context uses only CURRENT points, avoiding ghost trails from untracked
    # moving returns. Its RGB also comes exclusively from allowed source images.
    fixed=np.flatnonzero(labels==0);context=world_points[fixed]
    if len(context):
        _,ids=np.unique(np.floor(context/.25).astype(np.int32),axis=0,return_index=True)
        fixed=fixed[np.sort(ids)];fixed=fixed[np.linspace(0,len(fixed)-1,min(12000,len(fixed))).astype(int)]
    context=world_points[fixed];color=np.zeros((len(context),3),np.float32);best=np.full(len(context),-1.)
    for image,view,(f,cam) in zip(images,views,source_inputs):
        if f!=frame:continue
        uv,z,valid=project(context,view,stream.K,width,height);ids=np.flatnonzero(valid)
        score=z[ids]/np.maximum(np.linalg.norm(context[ids]-np.linalg.inv(view)[:3,3],axis=1),1e-6)
        take=score>best[ids];ids=ids[take];u,v=uv[ids].astype(int).T
        color[ids]=image[v,u]/255.;best[ids]=score[take]
    context=context[best>=0];color=color[best>=0]
    top=np.concatenate(input_colors);quantized=top//8
    key=quantized[:,0].astype(int)*1024+quantized[:,1].astype(int)*32+quantized[:,2]
    code=np.bincount(key,minlength=32768).argmax();sky=np.median(top[key==code],axis=0).astype(np.float32)/255.
    rays=np.flatnonzero(labels>0);rays=rays[np.linspace(0,len(rays)-1,min(len(rays),512)).astype(int)] if len(rays) else rays
    ground_normal_local=np.array([-fit[0], -fit[1], 1.], np.float32)
    ground_normal_local/=max(float(np.linalg.norm(ground_normal_local)), 1e-6)
    ground_point_world=ego[:3,:3]@np.array([0.,0.,fit[2]],np.float32)+ego[:3,3]
    ground_normal_world=ego[:3,:3]@ground_normal_local
    ground_plane=np.r_[ground_normal_world, -float(ground_normal_world@ground_point_world)].astype(np.float32)
    data=dict(anchors=torch.from_numpy(np.concatenate(anchors)),query_group=torch.from_numpy(np.concatenate(groups)),
              query_kind=torch.from_numpy(kinds[np.concatenate(groups)]),query_code=torch.from_numpy(np.concatenate(codes)),
              base_scales=torch.from_numpy(np.concatenate(scales)),base_quats=torch.from_numpy(np.concatenate(quats)),
              normal=torch.from_numpy(np.concatenate(normals)),kind=torch.from_numpy(kinds),dims=torch.from_numpy(dims),
              transform=torch.from_numpy(transforms),source_image=torch.from_numpy(np.stack(images)),
              source_view=torch.from_numpy(np.stack(views)),source_transform=torch.from_numpy(np.stack(Ts)),
              source_alive=torch.from_numpy(np.stack(alive)),source_K=torch.from_numpy(stream.K),
              source_frames=torch.tensor([f for f,c in source_inputs]),source_cameras=torch.tensor([c for f,c in source_inputs]),
              context_xyz=torch.from_numpy(context.astype(np.float32)),context_rgb=torch.from_numpy(color),
              context_spacing=torch.full((len(context),),.08),K=torch.from_numpy(stream.K),width=width,height=height,
              sky_rgb=torch.from_numpy(sky),ray_end=torch.from_numpy(world_points[rays].astype(np.float32)),
              can=torch.tensor([stream.index['frames'][frame]['can'][k] for k in ['speed','yawRate']],dtype=torch.float32),
              dt=stream.index['frames'][frame]['t']-stream.index['frames'][frame-1]['t'],
              actor_velocity=torch.tensor([[0.,0.],[0.,0.],*[a['velocity'].tolist() for a in actors]],dtype=torch.float32),
              c2e=torch.tensor(np.stack([np.vstack([c['c2e'],[0,0,0,1]]) for c in clip.calib]),dtype=torch.float32),
              ray_origin=torch.from_numpy((np.array([0.,clip.lidar['mountAhead'],clip.lidar['mountHeight']])@ego[:3,:3].T+ego[:3,3]).astype(np.float32)),
              ray_kind=torch.from_numpy(labels[rays]),ray_sigma=torch.from_numpy((.025+.002*points[rays,3]).astype(np.float32)))
    data['ground_plane']=torch.from_numpy(ground_plane)
    meta=dict(version=VERSION,frame=frame,holdout=holdout,source_inputs=source_inputs,pose='causal CAN only',
              actor_ids=[a['id'] for a in actors],actor_count=len(actors),road_queries=len(xy),far_road_queries=len(far),
              actors_provisional=sum(not a['reliable'] for a in actors),context_policy='current scan only',ground_plane=fit.tolist())
    return data,meta


def observation(stream,frame,cam):
    """Supervision/evaluation only. May read a future frame; never called by prepare."""
    state=stream.state(frame);ego=matrix(*state['pose']);cal=stream.clip.calib[cam]
    view=np.linalg.inv(ego@np.vstack([cal['c2e'],[0,0,0,1]])).astype(np.float32)
    image=np.asarray(Image.open(stream.clip.image_path(frame,cam)).convert('RGB')).copy();height,width=image.shape[:2]
    points=stream.clip.points(frame);world=points[:,:3]@ego[:3,:3].T+ego[:3,3];kinds=point_kinds(world,state)
    uv,z,valid=project(world,view,stream.K,width,height);ids=np.flatnonzero(valid);ids=ids[np.argsort(z[ids],kind='stable')]
    pixels=uv[ids,1].astype(int)*width+uv[ids,0].astype(int);_,first=np.unique(pixels,return_index=True);ids=ids[first]
    u,v=uv[ids].astype(int).T;depth=np.full((height,width),np.inf,np.float32);kind=np.zeros((height,width),np.int64)
    depth[v,u]=z[ids];kind[v,u]=kinds[ids]
    return dict(rgb=torch.from_numpy(image),view=torch.from_numpy(view),depth=torch.from_numpy(depth),kind=torch.from_numpy(kind))
