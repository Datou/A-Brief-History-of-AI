"""Metric static RGB geometry from calibrated prefix views. No simulator data."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).parent))
from sensor_log import load_stream,matrix


def project(P,K,T):
    q=(P-T[:3,3])@T[:3,:3];uv=q[:,:2]/q[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
    return uv,q[:,2]


def actor_mask(stream,f,k,shape):
    mask=np.zeros(shape[:2],np.uint8);state=stream.state(f)
    C=matrix(*state['pose'])@np.vstack([stream.clip.calib[k]['c2e'],[0,0,0,1]])
    for a in state['actors']:
        p=np.array([[x*a['dims'][0]/2,y*a['dims'][1]/2,z*a['dims'][2]] for x in [-1,1] for y in [-1,1] for z in [0,1]])
        p=p@a['transform'][:3,:3].T+a['transform'][:3,3];uv,d=project(p,stream.K,C)
        if (d>.5).all():cv2.fillConvexPoly(mask,cv2.convexHull(uv.round().astype(np.int32)),255)
    return cv2.dilate(mask,np.ones((7,7),np.uint8))>0


def sky_region(image):
    """Only colour-connected sky from the top border; grey walls are not sky."""
    top=image[:2].reshape(-1,3).astype(int);blue=top[:,2]>top[:,0]+10
    if blue.sum()<image.shape[1]//8:return np.zeros(image.shape[:2],bool)
    colour=np.median(top[blue],axis=0);allowed=(abs(image.astype(float)-colour).max(2)<8).astype(np.uint8)
    _,labels=cv2.connectedComponents(allowed,8);ids=np.unique(labels[:2][allowed[:2]>0])
    return np.isin(labels,ids)&(allowed>0)


def reconstruct(clip,poses,endpoint):
    cv2.setNumThreads(4);stream=load_stream(clip,poses);assert len(stream.index['frames'])==endpoint+1
    sift=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.015,edgeThreshold=15)
    allrows=[];views=[]
    for k in range(6):
        image=cv2.imread(stream.clip.image_path(endpoint,k));gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        kp,desc=sift.detectAndCompute(gray,(~actor_mask(stream,endpoint,k,image.shape)).astype(np.uint8)*255)
        C=matrix(*stream.state(endpoint)['pose'])@np.vstack([stream.clip.calib[k]['c2e'],[0,0,0,1]])
        K=stream.K.astype(float);P=K@np.linalg.inv(C)[:3];rows=[];refs=[]
        for f in range(0,endpoint-4,5):
            other=cv2.imread(stream.clip.image_path(f,k));key,des=sift.detectAndCompute(cv2.cvtColor(other,cv2.COLOR_BGR2GRAY),(~actor_mask(stream,f,k,other.shape)).astype(np.uint8)*255)
            T=matrix(*stream.state(f)['pose'])@np.vstack([stream.clip.calib[k]['c2e'],[0,0,0,1]])
            if desc is None or des is None or np.linalg.norm(C[:3,3]-T[:3,3])<.5:continue
            refs.append(dict(frame=f,image=other[:,:,::-1].copy(),T=T,mask=actor_mask(stream,f,k,other.shape)))
            matches=cv2.BFMatcher().knnMatch(desc,des,k=2)
            pairs=[(a.queryIdx,a.trainIdx) for a,b in matches if a.distance<.7*b.distance]
            if not pairs:continue
            ids=np.array([a for a,b in pairs]);u=np.array([kp[a].pt for a,b in pairs]);v=np.array([key[b].pt for a,b in pairs])
            Q=cv2.triangulatePoints(P,K@np.linalg.inv(T)[:3],(u+.5).T,(v+.5).T).T;xyz=Q[:,:3]/Q[:,3:]
            a,da=project(xyz,K,C);b,db=project(xyz,K,T)
            ra=xyz-C[:3,3];rb=xyz-T[:3,3];angle=np.degrees(np.arccos(np.clip((ra*rb).sum(1)/(np.linalg.norm(ra,axis=1)*np.linalg.norm(rb,axis=1)),-1,1)))
            good=(da>5)&(db>5)&(da<260)&(db<300)&(np.linalg.norm(a-u-.5,axis=1)<.6)&(np.linalg.norm(b-v-.5,axis=1)<.6)&(angle>.8)&(xyz[:,2]>.5)&(xyz[:,2]<40)
            for j in np.flatnonzero(good):rows.append((int(ids[j]),xyz[j],f,u[j]))
        # Continuous tracks add low-texture cartoon corners that SIFT misses.
        corners=cv2.goodFeaturesToTrack(gray,1200,.003,3,mask=(~actor_mask(stream,endpoint,k,image.shape)).astype(np.uint8)*255)
        if corners is not None:
            original=corners[:,0].copy();q=corners.copy();ids=np.arange(len(q));previous=gray
            for f in range(endpoint-1,-1,-1):
                current=cv2.cvtColor(cv2.imread(stream.clip.image_path(f,k)),cv2.COLOR_BGR2GRAY)
                nxt,status,err=cv2.calcOpticalFlowPyrLK(previous,current,q,None,winSize=(15,15),maxLevel=3)
                back,st2,_=cv2.calcOpticalFlowPyrLK(current,previous,nxt,None,winSize=(15,15),maxLevel=3)
                ok=(status[:,0]>0)&(st2[:,0]>0)&(np.linalg.norm(back[:,0]-q[:,0],axis=1)<.35)&(err[:,0]<15)
                xy=nxt[:,0].round().astype(int);ok&=(xy[:,0]>=0)&(xy[:,0]<gray.shape[1])&(xy[:,1]>=0)&(xy[:,1]<gray.shape[0])
                am=actor_mask(stream,f,k,image.shape);xy[:,0]=xy[:,0].clip(0,gray.shape[1]-1);xy[:,1]=xy[:,1].clip(0,gray.shape[0]-1);ok&=~am[xy[:,1],xy[:,0]]
                ids,q=ids[ok],nxt[ok];previous=current
                if len(ids)<3:break
                if f%5 or endpoint-f<8:continue
                T=matrix(*stream.state(f)['pose'])@np.vstack([stream.clip.calib[k]['c2e'],[0,0,0,1]])
                u=original[ids];v=q[:,0];Q=cv2.triangulatePoints(P,K@np.linalg.inv(T)[:3],(u+.5).T.astype(float),(v+.5).T.astype(float)).T;xyz=Q[:,:3]/Q[:,3:]
                aa,da=project(xyz,K,C);bb,db=project(xyz,K,T)
                ra=xyz-C[:3,3];rb=xyz-T[:3,3];angle=np.degrees(np.arccos(np.clip((ra*rb).sum(1)/(np.linalg.norm(ra,axis=1)*np.linalg.norm(rb,axis=1)),-1,1)))
                good=(da>5)&(db>5)&(da<260)&(db<300)&(np.linalg.norm(aa-u-.5,axis=1)<.6)&(np.linalg.norm(bb-v-.5,axis=1)<.6)&(angle>1.2)&(xyz[:,2]>.5)&(xyz[:,2]<40)
                for j in np.flatnonzero(good):rows.append((int(ids[j])+len(kp),xyz[j],f,u[j]))
        confirmed=[]
        for id in sorted({r[0] for r in rows}):
            group=[r for r in rows if r[0]==id]
            if len(group)<2:continue
            xyz=np.stack([r[1] for r in group]);p=np.median(xyz,axis=0);distance=np.linalg.norm(p-C[:3,3]);ok=np.linalg.norm(xyz-p,axis=1)<max(.3,.01*distance)
            if ok.sum()<2:continue
            confirmed.append(dict(xyz=np.median(xyz[ok],axis=0),uv=group[0][3],support=int(ok.sum())))
        views.append(dict(camera=k,image=image[:,:,::-1].copy(),mask=actor_mask(stream,endpoint,k,image.shape),T=C,K=K,refs=refs,points=confirmed))
        allrows.extend(dict(camera=k,xyz=p['xyz'].tolist(),uv=p['uv'].tolist(),support=p['support']) for p in confirmed)
        print('camera',k,'verified RGB points',len(confirmed),flush=True)
    return views,allrows



def region_surfaces(views):
    """Grow RGB-bounded surfaces from metric corners under a Manhattan prior.

    Each accepted region needs multiple metric corners AND agreement in at
    least two earlier views. Geometry/colours never come from simulator labels.
    """
    result={k:[] for k in ('xyz','rgb','radius','ci','uv','normal')};stats=[]
    for view in views:
        image=view['image'];H,W=image.shape[:2];K,T=view['K'],view['T']
        yy,xx=np.indices((H,W));uv=np.stack([xx.ravel()+.5,yy.ravel()+.5],1)
        rays=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(H*W)]@T[:3,:3].T
        color=image.reshape(-1,3).astype(float)/255;sky=sky_region(image).ravel()
        xyzs=np.array([p['xyz'] for p in view['points']]);pixels=np.array([p['uv'] for p in view['points']])
        if len(xyzs)<2:continue
        smooth=cv2.pyrMeanShiftFiltering(image,3,8);quant=smooth//16
        codes=(quant[:,:,0].astype(int)*256+quant[:,:,1]*16+quant[:,:,2])
        best=np.full(H*W,np.inf);chosen=np.zeros((H*W,3));normals=np.zeros((H*W,3));regions=0
        for code in np.unique(codes):
            palette=np.array([code//256,(code//16)%16,code%16])*16+8
            allowed=(abs(smooth.astype(int)-palette).max(2)<=12)&~view['mask']&~sky.reshape(H,W)
            count,labels,sizes,_=cv2.connectedComponentsWithStats(allowed.astype(np.uint8),8)
            for label in range(1,count):
                if sizes[label,cv2.CC_STAT_AREA]<25:continue
                region=labels==label;edge=cv2.dilate(region.astype(np.uint8),np.ones((5,5),np.uint8))>0
                px=pixels.round().astype(int);near=edge[px[:,1].clip(0,H-1),px[:,0].clip(0,W-1)]
                seeds=xyzs[near]
                if len(seeds)<2:continue
                ids=np.flatnonzero(region);winner=None
                for normal in np.eye(3):
                    values=seeds@normal;d=-float(np.median(values));support=abs(values+d)<.9
                    # Independent spatial corners, not duplicate descriptors.
                    if len(np.unique(np.round(seeds[support]/.4),axis=0))<2:continue
                    denominator=rays[ids]@normal;depth=-(T[:3,3]@normal+d)/np.where(abs(denominator)>1e-6,denominator,1e-6)
                    xyz=T[:3,3]+rays[ids]*depth[:,None]
                    good=(depth>10)&(depth<260)&(xyz[:,2]>.5)&(xyz[:,2]<40)
                    hits=np.zeros(len(ids),int);err=np.zeros(len(ids))
                    for ref in view['refs']:
                        p,z=project(xyz,K,ref['T']);x,y=p[:,0],p[:,1]
                        ok=good&(z>1)&(x>1)&(x<W-2)&(y>1)&(y<H-2)
                        ok&=~ref['mask'][y.astype(int).clip(0,H-1),x.astype(int).clip(0,W-1)]
                        c=cv2.remap(ref['image'].astype(np.float32)/255,(x-.5).astype(np.float32)[:,None],(y-.5).astype(np.float32)[:,None],cv2.INTER_LINEAR)[:,0]
                        difference=abs(c-color[ids]).mean(1);seen=ok&(difference<.04)
                        hits+=seen;err+=np.where(seen,difference,0)
                    accepted=good&(hits>=2)
                    if accepted.sum()<20:continue
                    quality=float(accepted.sum())/(float(region.sum()))-float(np.median(abs(values[support]+d)))*.1
                    if winner is None or quality>winner[0]:winner=(quality,accepted,xyz,depth,normal,err/np.maximum(hits,1),support.sum())
                if winner is None:continue
                quality,accepted,xyz,depth,normal,error,support=winner;score=error+.01/np.maximum(quality,.01)
                take=accepted&(score<best[ids]);idx=ids[take]
                best[idx]=score[take];chosen[idx]=xyz[take];normals[idx]=normal
                if len(idx):regions+=1
        ids=np.flatnonzero(np.isfinite(best))
        z=((chosen[ids]-T[:3,3])@T[:3,:3])[:,2]
        for key,value in [('xyz',chosen[ids]),('rgb',color[ids]),('radius',z/K[0,0]*.65),('ci',np.full(len(ids),view['camera'])),('uv',uv[ids]),('normal',normals[ids])]:result[key].append(value)
        stats.append(dict(camera=view['camera'],regions=regions,pixels=len(ids)))
    return {k:np.concatenate(v) for k,v in result.items()},stats


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--clip',required=True);ap.add_argument('--poses',required=True);ap.add_argument('--endpoint',type=int,default=69);ap.add_argument('--out',required=True);ap.add_argument('--surface-scale',type=float,default=1.);args=ap.parse_args()
    views,rows=reconstruct(args.clip,args.poses,args.endpoint)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    (out/'rgb-points.json').write_text(json.dumps(dict(input_max_frame=args.endpoint,points=rows),indent=2))
    import pickle
    with (out/'views.pkl').open('wb') as f:pickle.dump(views,f)
    assert 0<args.surface_scale<=1
    if args.surface_scale!=1:
        scale=args.surface_scale
        for v in views:
            v['image']=cv2.resize(v['image'],None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            v['mask']=cv2.resize(v['mask'].astype(np.uint8),v['image'].shape[1::-1],interpolation=cv2.INTER_NEAREST)>0
            v['K'][:2]*=scale
            for p in v['points']:p['uv']=(p['uv']+.5)*scale-.5
            for r in v['refs']:
                r['image']=cv2.resize(r['image'],v['image'].shape[1::-1],interpolation=cv2.INTER_AREA)
                r['mask']=cv2.resize(r['mask'].astype(np.uint8),v['image'].shape[1::-1],interpolation=cv2.INTER_NEAREST)>0
    data,stats=region_surfaces(views)
    data['uv']/=args.surface_scale
    data['metadata']=json.dumps(dict(clip=str(Path(args.clip).resolve()),input_max_frame=args.endpoint,pose_file=str(Path(args.poses).resolve()),
        pose_sha256=hashlib.sha256(Path(args.poses).read_bytes()).hexdigest(),source='calibrated multi-view RGB, no audit',planes=stats))
    np.savez_compressed(out/'surfaces.npz',**data);print('verified surface pixels',len(data['xyz']),flush=True)
