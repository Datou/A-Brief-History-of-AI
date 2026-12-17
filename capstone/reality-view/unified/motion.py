"""Sensor-only ownership and rigid motion; no asset names or target RGB/LiDAR.

Registration changes coordinate frames, never deletes measured actor points.
Source holdout checks reject corrections that merely slide along a partial surface.
"""
import copy
import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

REVISION = 'source-rigid-consistency-v2'


def code_hash():
    # The constructor applies membership unions and source transforms, so its
    # integration is part of the cached policy as well as this module's solver.
    return hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('data.py').read_bytes()).hexdigest()


def at(track, frame):
    k = np.searchsorted(track['frames'], frame)
    if k == len(track['frames']) or track['frames'][k] != frame:
        return None
    return np.array([track['x'][k], track['y'][k], track['yaw'][k]], float)


def matrix(pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.array([[c,-s,0.,pose[0]], [s,c,0.,pose[1]], [0.,0.,1.,0.], [0.,0.,0.,1.]])


def parameters(T):
    return np.array([T[0,3], T[1,3], np.arctan2(T[1,0], T[0,0])])


def angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def fragment_compatible(a, b, hz):
    gap = b['frames'][0] - a['frames'][-1]
    if a['cls'] != b['cls'] or not 1 <= gap <= 15:
        return False
    # A short visible fragment is uncertain, not evidence for stitching two very
    # different bodies. Repeated geometric support can still merge them below.
    if any(max(a[k],b[k])/max(.1,min(a[k],b[k])) > 1.6 for k in ('l','w','h')):
        return False
    pa, pb = at(a,a['frames'][-1]), at(b,b['frames'][0])
    yaw = abs(angle(pa[2]-pb[2]))
    if not a['moving'] or not b['moving']:
        yaw = min(yaw,abs(np.pi-yaw))
    if yaw > .35:
        return False
    def velocity(t, end):
        xy = np.stack([t['x'],t['y']],-1)
        frames = np.asarray(t['frames'])
        take = slice(-4,None) if end else slice(0,4)
        return np.median(np.diff(xy[take],axis=0)/np.diff(frames[take])[:,None],axis=0)*hz
    if min(len(a['frames']),len(b['frames'])) < 2:
        return False
    va, vb = velocity(a,True), velocity(b,False)
    dt = gap/hz
    return bool(np.linalg.norm(pa[:2]+va*dt-pb[:2]) < .4+.3*dt
                and np.linalg.norm(va-vb) < 3.)


def strict_tracks(labels, hz, include_stationary):
    # Reuse the legacy stitch operation only AFTER a mutual-unique compatibility
    # check. Its unconditional endpoint-nearness rule remains unchanged for legacy.
    from track import link_tracks
    tracks = copy.deepcopy(labels['tracks'])
    while True:
        pairs = [(i,j) for i,a in enumerate(tracks) for j,b in enumerate(tracks)
                 if i != j and fragment_compatible(a,b,hz)]
        unique = [(i,j) for i,j in pairs
                  if sum(x==i for x,y in pairs)==1 and sum(y==j for x,y in pairs)==1]
        if not unique:
            break
        i,j = min(unique,key=lambda p:(tracks[p[0]]['id'],tracks[p[1]]['id']))
        merged = link_tracks([tracks[i],tracks[j]],max_dist=float('inf'))
        if len(merged) != 1:
            raise ValueError('Compatible fragments could not be stitched')
        tracks = [t for k,t in enumerate(tracks) if k not in (i,j)] + merged
    result = []
    for t in tracks:
        cls = t['cls']
        if cls not in ('vehicle','motorcycle','pedestrian'):
            continue
        moving = bool(t['moving'])
        speed = max(t.get('speed') or [0.])
        if cls in ('motorcycle','pedestrian'):
            moving |= len(t['frames'])>=3 and speed>(.4 if cls=='pedestrian' else 1.)
        else:
            moving |= bool(t.get('demoted')) and len(t['frames'])>=3 and speed>1.
        n = t.get('nobs',len(t.get('observed_frames',[])))
        lower = (.55,1.,1.8) if cls=='vehicle' else (.6,.2,.2)
        stationary = (include_stationary and n >= (6 if cls=='vehicle' else 3)
                      and lower[0]<=t['h']<=4.5 and t['w']>=lower[1] and t['l']>=lower[2])
        if moving or stationary:
            result.append(t)
    return sorted(result,key=lambda t:t['id'])


def corners(track, frame):
    T = matrix(at(track,frame))
    local = np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) * [track['l']/2,track['w']/2]
    return local@T[:2,:2].T+T[:2,3]


def overlap(a,b,frame):
    poly = corners(a,frame).tolist()
    boundary = corners(b,frame)
    for start,end in zip(boundary,np.roll(boundary,-1,axis=0)):
        output=[]
        for p,q in zip(poly,poly[1:]+poly[:1]):
            p,q=np.asarray(p),np.asarray(q)
            edge=end-start;dp=p-start;dq=q-start
            crossp=edge[0]*dp[1]-edge[1]*dp[0];crossq=edge[0]*dq[1]-edge[1]*dq[0]
            if crossp>=0:output.append(p)
            if (crossp>=0)!=(crossq>=0):output.append(p+(q-p)*crossp/(crossp-crossq))
        poly=output
        if not poly:return 0.
    p=np.asarray(poly);area=abs(np.dot(p[:,0],np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1)))/2
    return area/(a['l']*a['w']+b['l']*b['w']-area)


def merge_ownership(tracks, frames, clouds, owners, center):
    """Merge a split rigid body only with overlapping boxes AND touching source geometry."""
    pairs=[]
    for i,a in enumerate(tracks):
        if a['cls'] not in ('vehicle','motorcycle'):continue
        for j in range(i+1,len(tracks)):
            b=tracks[j]
            if a['cls']!=b['cls']:continue
            common=[f for f in frames if at(a,f) is not None and at(b,f) is not None]
            if len(common)<2 or sum(overlap(a,b,f)>.25 for f in common)<2:continue
            if np.median([abs(angle(at(a,f)[2]-at(b,f)[2])) for f in common])>.35:continue
            contact=False
            for frame,p,owner in zip(frames,clouds,owners):
                if frame not in common:continue
                pa,pb=p[owner==i],p[owner==j]
                if min(len(pa),len(pb))<24:continue
                # Contact alone also occurs at bumpers in a queue. Two complete
                # bodies must not become one implausibly long/wide actor.
                R=matrix(at(a,frame))[:2,:2]
                extent=np.ptp(np.concatenate([pa,pb])[:,:2]@R,axis=0)
                if np.any(extent>1.5*np.array([max(a['l'],b['l']),max(a['w'],b['w'])])+.3):continue
                heights=[max(.1,float(np.ptp(np.quantile(q[:,2],[.05,.95])))) for q in (pa,pb)]
                if max(heights)/min(heights)>1.35:continue
                d,_=cKDTree(pb).query(pa)
                take=np.argsort(d)[:32]
                if np.median(d[take])<.12 and np.ptp(pa[take,2])>.15:
                    contact=True
            if contact:pairs.append((i,j))
    # Only isolated pairs: an ambiguous three-body crowd must not collapse into one.
    pairs=[(i,j) for i,j in pairs if sum(i in p for p in pairs)==1 and sum(j in p for p in pairs)==1]
    consumed=set();result=[];events=[]
    for i,j in pairs:
        primary,child=sorted((tracks[i],tracks[j]),key=lambda t:(-t.get('nobs',0),t['id']))
        common=sorted((set(primary['frames'])&set(child['frames']))-{center})
        relative=[parameters(np.linalg.inv(matrix(at(primary,f)))@matrix(at(child,f))) for f in common]
        offset=np.median(relative,axis=0);offset[2]=np.arctan2(np.sin(np.array(relative)[:,2]).mean(),np.cos(np.array(relative)[:,2]).mean())
        inverse=np.linalg.inv(matrix(offset))
        merged=copy.deepcopy(primary)
        merged['frames']=sorted(set(primary['frames'])|set(child['frames']))
        poses=[at(primary,f) if at(primary,f) is not None else parameters(matrix(at(child,f))@inverse) for f in merged['frames']]
        for k,column in (('x',0),('y',1),('yaw',2)):merged[k]=[float(p[column]) for p in poses]
        merged['source_members']=[primary,child]
        merged['aliases']=sorted(set(primary.get('linked',[primary['id']])+child.get('linked',[child['id']])))
        merged['nobs']=primary.get('nobs',0)+child.get('nobs',0)
        result.append(merged);consumed.update((i,j));events.append({'primary':primary['id'],'aliases':merged['aliases']})
    result += [t for i,t in enumerate(tracks) if i not in consumed]
    return sorted(result,key=lambda t:t['id']),events


def sample(points, colors):
    _,take=np.unique(np.floor(points/.07).astype(int),axis=0,return_index=True)
    if len(take)>1024:take=take[np.linspace(0,len(take)-1,1024,dtype=int)]
    return points[take],colors[take]


def rigid_fit(points,colors,reference,reference_colors):
    p,pc=sample(points,colors);q,qc=sample(reference,reference_colors)
    if min(len(p),len(q))<32:return np.eye(4),False
    tree=cKDTree(q);_,near=tree.query(q,k=min(12,len(q)))
    local=q[near];v=local-local.mean(1,keepdims=True)
    eigen,axes=np.linalg.eigh(np.einsum('nki,nkj->nij',v,v)/local.shape[1])
    normals=axes[:,:,0];planar=(eigen[:,0]<.15*eigen[:,1])&(eigen[:,1]>1e-5)
    starts=[np.eye(4)]
    if planar.sum()>=32:
        # Only move in directions constrained by observed surface normals.
        G=normals[planar,:2].T@normals[planar,:2]/planar.sum()
        value,basis=np.linalg.eigh(G);P=basis[:,value>.05]@basis[:,value>.05].T
        shift=P@(np.median(q[:,:2],axis=0)-np.median(p[:,:2],axis=0))
        limit=max(1.,float(np.linalg.norm(np.ptp(p[:,:2],axis=0))),float(np.linalg.norm(np.ptp(q[:,:2],axis=0))))
        if .5<np.linalg.norm(shift)<=limit:starts.append(matrix([*shift,0.]))
    candidates=[]
    for initial in starts:
        T=initial.copy();success=False
        for _ in range(15):
            current=p@T[:3,:3].T+T[:3,3]
            distance,indices=tree.query(current,k=min(8,len(q)))
            color=np.abs(pc[:,None]-qc[indices]).mean(-1)
            best=(distance**2+(.15*color)**2).argmin(1)
            ids=indices[np.arange(len(p)),best];d=distance[np.arange(len(p)),best]
            good=(d<.6)&planar[ids]&(color[np.arange(len(p)),best]<.3)
            if good.sum()<32:break
            x=current[good];normal=normals[ids[good]]
            residual=((x-q[ids[good]])*normal).sum(-1)
            J=np.stack([normal[:,0],normal[:,1],-normal[:,0]*x[:,1]+normal[:,1]*x[:,0]],-1)
            w=np.minimum(1.,.05/np.maximum(np.abs(residual),1e-6))
            H=(J.T*w)@J/len(J);g=J.T@(w*residual)/len(J);prior=np.array([.005,.005,.02])
            delta=-np.linalg.solve(H+np.diag(prior),g+prior*parameters(T@np.linalg.inv(initial)))
            proposed=matrix(delta)@T
            if np.linalg.norm((proposed@np.linalg.inv(initial))[:2,3])>1. or abs(parameters(proposed)[2])>.35:break
            T=proposed;success=True
            if np.linalg.norm(delta)<1e-4:break
        if success:
            current=p@T[:3,:3].T+T[:3,3]
            d,near=tree.query(current);dr,nr=cKDTree(current).query(q)
            score=(np.minimum(d,.3).mean()+np.minimum(dr,.3).mean())/2
            score+=.1*(np.abs(pc-qc[near]).mean()+np.abs(qc-pc[nr]).mean())/2
            candidates.append((score,T))
    return (min(candidates,key=lambda x:x[0])[1],True) if candidates else (np.eye(4),False)

def interpolate(frames, poses, frame):
    if len(frames)<2 or not frames[0]<frame<frames[-1]:return None
    values=np.stack([parameters(T) for T in poses]);values[:,2]=np.unwrap(values[:,2])
    return matrix(PchipInterpolator(frames,values,axis=0,extrapolate=False)(frame))


def consistency(points, colors, reference, reference_colors):
    distance,near=cKDTree(reference).query(points)
    return np.array([np.median(distance),np.percentile(distance,90),np.abs(colors-reference_colors[near]).mean()])


def _register_direct(track, frames, clouds, colors, owners, index, center):
    observations=[]
    for frame,p,rgb,owner in zip(frames,clouds,colors,owners):
        pose=at(track,frame);mask=owner==index
        if pose is None or mask.sum()<32:continue
        T=matrix(pose);q=(p[mask]-T[:3,3])@T[:3,:3]
        q,c=sample(q,rgb[mask]);observations.append((frame,q,c,T))
    observations.sort(key=lambda o:o[0])
    original={f:matrix(at(track,f)) for f in frames if at(track,f) is not None}
    event={'track':track['id'],'accepted':False,'reason':'insufficient source support'}
    if track['cls']=='pedestrian' or len(observations)<3:return original,matrix(at(track,center)),event
    anchor=min(range(len(observations)),key=lambda i:(abs(observations[i][0]-center),-len(observations[i][1]),observations[i][0]))
    reference=observations[anchor]
    adjusted=[];corrected=[]
    for i,(f,p,c,T) in enumerate(observations):
        N,valid=(np.eye(4),True) if i==anchor else rigid_fit(p,c,reference[1],reference[2])
        adjusted.append(p@N[:3,:3].T+N[:3,3]);corrected.append(T@np.linalg.inv(N))
    checks=[];repairs=[]
    for held,(f,p,c,T) in enumerate(observations):
        if held in (anchor,0,len(observations)-1):continue
        keep=[i for i in range(len(observations)) if i!=held]
        predicted=interpolate([observations[i][0] for i in keep],[corrected[i] for i in keep],f)
        if predicted is None:continue
        world=p@T[:3,:3].T+T[:3,3];candidate=(world-predicted[:3,3])@predicted[:3,:3]
        ref_colors=np.concatenate([observations[i][2] for i in keep])
        baseline=consistency(p,c,np.concatenate([observations[i][1] for i in keep]),ref_colors)
        other_points=np.concatenate([adjusted[i] for i in keep])
        proposed=consistency(candidate,c,other_points,ref_colors)
        fitted=consistency(adjusted[held],c,other_points,ref_colors)
        checks.append((baseline,proposed))
        # A held-out pose can be far outside the local ICP basin. A successful
        # holdout is evidence for REPAIRING that source pose, not just permission
        # to interpolate the target through the same bad pose again.
        if proposed[0]<.8*fitted[0] and proposed[1]<=fitted[1] and proposed[2]<=fitted[2]:
            repairs.append((held,predicted,candidate))
    event['source_holdouts']=[{'before':a.tolist(),'after':b.tolist()} for a,b in checks]
    if not checks:
        event['reason']='no independent bracketing source holdout';return original,matrix(at(track,center)),event
    before,after=np.mean([a for a,b in checks],axis=0),np.mean([b for a,b in checks],axis=0)
    for held,predicted,candidate in repairs:
        corrected[held]=predicted;adjusted[held]=candidate
    target=interpolate([o[0] for o in observations],corrected,center)
    if target is None or not (after[0]<.98*before[0] and after[1]<=1.05*before[1] and after[2]<=before[2]+.02):
        event['reason']='source holdout did not improve geometry and preserve color';return original,matrix(at(track,center)),event
    original.update({o[0]:T for o,T in zip(observations,corrected)})
    correction=parameters(target)-at(track,center);correction[2]=angle(correction[2])
    event.update(accepted=True,reason='source holdout improved',target_correction=correction.tolist(),
                 source_pose_repairs=[observations[i][0] for i,T,p in repairs])
    return original,target,event


def _graph_transforms(nodes,anchor,edges):
    transforms={anchor:np.eye(4)}
    while len(transforms)<len(nodes):
        choices=[(confidence,i,j,N) for (i,j),(N,confidence) in edges.items()
                 if i in nodes and j in transforms and i not in transforms]
        if not choices:return None
        _,i,j,N=max(choices,key=lambda x:(x[0],-x[1],-x[2]))
        transforms[i]=transforms[j]@N
    return transforms


def _supported_improvement(before,after,spacing):
    return (before[0]-after[0]>max(.005,.2*spacing)
            and after[1]<=1.05*before[1] and after[2]<=before[2]+1/255)


def register_sources(track,frames,clouds,colors,owners,index,center):
    poses,target,event=_register_direct(track,frames,clouds,colors,owners,index,center)
    if track['cls']=='pedestrian':return poses,target,event
    obs=[]
    for f,p,c,o in zip(frames,clouds,colors,owners):
        pose=at(track,f);take=o==index
        if pose is None or take.sum()<32:continue
        T=matrix(pose);q=(p[take]-T[:3,3])@T[:3,:3];q,c=sample(q,c[take]);obs.append((f,q,c,T))
    obs.sort(key=lambda o:o[0])
    if len(obs)<3:return poses,target,event
    reference=min(range(len(obs)),key=lambda i:(abs(obs[i][0]-center),-len(obs[i][1]),obs[i][0]))
    spacing=float(np.median(cKDTree(obs[reference][1]).query(obs[reference][1],k=2)[0][:,1]))
    event=dict(event,source_resolution=spacing)
    had_repairs=bool(event.get('source_pose_repairs'))
    checks=event.get('source_holdouts',[])
    if checks:
        before=np.mean([c['before'] for c in checks],axis=0);after=np.mean([c['after'] for c in checks],axis=0)
        if event['accepted'] and not _supported_improvement(before,after,spacing):
            poses={f:matrix(at(track,f)) for f in frames if at(track,f) is not None};target=matrix(at(track,center))
            event=dict(event,accepted=False,reason='improvement below source resolution or color regressed')
            event.pop('source_pose_repairs',None)
    if not checks or not (max(c['before'][0] for c in checks)>spacing or had_repairs):
        return poses,target,event
    edges={}
    for i in range(len(obs)):
        for j in range(i+1,len(obs)):
            N,ok=rigid_fit(obs[i][1],obs[i][2],obs[j][1],obs[j][2])
            M,ok2=rigid_fit(obs[j][1],obs[j][2],obs[i][1],obs[i][2])
            if not (ok and ok2):continue
            p=obs[i][1];q=obs[j][1];transformed=p@N[:3,:3].T+N[:3,3]
            cycle=M@N
            if np.median(np.linalg.norm(p@cycle[:3,:3].T+cycle[:3,3]-p,axis=1))>.14:continue
            d,near=cKDTree(q).query(transformed);reverse,_=cKDTree(transformed).query(q)
            overlap=min(float((d<.15).mean()),float((reverse<.15).mean()))
            color=float(np.abs(obs[i][2]-obs[j][2][near]).mean())
            confidence=overlap*np.exp(-color/.15)
            if confidence<.2:continue
            edges[i,j]=N,confidence;edges[j,i]=M,confidence
    if not edges:return poses,target,event
    anchor=max(range(len(obs)),key=lambda i:(sum(w for (a,b),(N,w) in edges.items() if a==i),-abs(obs[i][0]-center)))
    nodes=list(range(len(obs)));N=_graph_transforms(nodes,anchor,edges)
    if N is None:return poses,target,event
    adjusted=[o[1]@N[i][:3,:3].T+N[i][:3,3] for i,o in enumerate(obs)]
    corrected=[o[3]@np.linalg.inv(N[i]) for i,o in enumerate(obs)]
    checks=[];repairs=[]
    for held,(f,p,c,T) in enumerate(obs):
        if held in (anchor,0,len(obs)-1):continue
        keep=[i for i in nodes if i!=held];other=_graph_transforms(keep,anchor,edges)
        if other is None:continue
        Ts=[obs[i][3]@np.linalg.inv(other[i]) for i in keep]
        predicted=interpolate([obs[i][0] for i in keep],Ts,f)
        if predicted is None:continue
        world=p@T[:3,:3].T+T[:3,3];candidate=(world-predicted[:3,3])@predicted[:3,:3]
        reference=np.concatenate([obs[i][1]@other[i][:3,:3].T+other[i][:3,3] for i in keep])
        refcolors=np.concatenate([obs[i][2] for i in keep])
        before=consistency(p,c,np.concatenate([obs[i][1] for i in keep]),refcolors)
        after=consistency(candidate,c,reference,refcolors);fitted=consistency(adjusted[held],c,reference,refcolors)
        checks.append((before,after))
        if after[0]<.8*fitted[0] and after[1]<=fitted[1] and after[2]<=fitted[2]:repairs.append((held,predicted))
    if not checks:return poses,target,event
    before=np.mean([a for a,b in checks],axis=0);after=np.mean([b for a,b in checks],axis=0)
    if not _supported_improvement(before,after,spacing):return poses,target,event
    for held,T in repairs:corrected[held]=T
    target2=interpolate([o[0] for o in obs],corrected,center)
    if target2 is None:return poses,target,event
    poses={f:matrix(at(track,f)) for f in frames if at(track,f) is not None}
    poses.update({o[0]:T for o,T in zip(obs,corrected)})
    correction=parameters(target2)-at(track,center);correction[2]=angle(correction[2])
    return poses,target2,{'track':track['id'],'accepted':True,'reason':'source pose graph passed holdout',
        'source_holdouts':[{'before':a.tolist(),'after':b.tolist()} for a,b in checks],
        'target_correction':correction.tolist(),'source_pose_repairs':[obs[i][0] for i,T in repairs],
        'source_resolution':spacing,'anchor_frame':obs[anchor][0],'pair_edges':len(edges)//2}
