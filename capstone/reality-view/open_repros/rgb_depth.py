"""Experimental metric calibration from triangulated RGB corners, never audit.

Context can be revised using the endpoint prefix; no earlier output is valid as
a streaming prediction. LiDAR fusion still takes precedence in the caller.
"""
import json
import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
import torch

from sensor_log import load_stream,matrix


class RGBDepth:
    def __init__(self,folder,clip,poses,endpoint):
        folder=Path(folder);meta=json.loads(str(np.load(folder/'surfaces.npz')['metadata']))
        assert Path(meta['clip']).resolve()==Path(clip).resolve() and meta['input_max_frame']==endpoint
        assert Path(meta['pose_file']).resolve()==Path(poses).resolve()
        assert meta['pose_sha256']==hashlib.sha256(Path(poses).read_bytes()).hexdigest()
        self.stream=load_stream(clip,poses);self.points=[];self.colors=[];self.rows=[]
        rows=json.loads((folder/'rgb-points.json').read_text())['points']
        for k in range(6):
            group=[p for p in rows if p['camera']==k]
            xyz=np.array([p['xyz'] for p in group]).reshape(-1,3)
            uv=np.array([p['uv'] for p in group]).reshape(-1,2)
            im=cv2.imread(self.stream.clip.image_path(endpoint,k))[:,:,::-1].copy().astype(np.float32)/255
            rgb=cv2.remap(im,uv[:,0].astype(np.float32)[:,None],uv[:,1].astype(np.float32)[:,None],cv2.INTER_LINEAR)[:,0] if len(uv) else np.empty((0,3))
            self.points.append(xyz);self.colors.append(rgb)

    def calibrate(self,disp,dense,lidar,frame):
        assert len(disp)==6
        result=dense.clone();H,W=dense.shape[1:];K=self.stream.K.copy()
        for k,xyz in enumerate(self.points):
            if len(xyz)<20:continue
            T=matrix(*self.stream.state(frame)['pose'])@np.vstack([self.stream.clip.calib[k]['c2e'],[0,0,0,1]])
            q=(xyz-T[:3,3])@T[:3,:3];z=q[:,2];uv=q[:,:2]/z[:,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
            im=cv2.imread(self.stream.clip.image_path(frame,k))[:,:,::-1].copy().astype(np.float32)/255
            u,v=uv[:,0]-.5,uv[:,1]-.5
            rgb=cv2.remap(im,u.astype(np.float32)[:,None],v.astype(np.float32)[:,None],cv2.INTER_LINEAR)[:,0]
            ok=(z>30)&(z<260)&(u>1)&(v>1)&(u<im.shape[1]-2)&(v<im.shape[0]-2)&(abs(rgb-self.colors[k]).mean(1)<.06)
            gx=uv[:,0]*W/im.shape[1]-.5;gy=uv[:,1]*H/im.shape[0]-.5
            d=disp[k].detach().cpu().numpy();original=dense[k].detach().cpu().numpy()
            sample=lambda a:cv2.remap(a,gx.astype(np.float32)[:,None],gy.astype(np.float32)[:,None],cv2.INTER_LINEAR)[:,0]
            x=sample(d);old=sample(original);ok&=np.isfinite(x)&(x>0)
            tiles=np.floor(uv[ok]/32).astype(int)
            x,z,old=x[ok],z[ok],old[ok]
            if len(x)<25 or np.ptp(x)<1e-5 or np.percentile(z,90)-np.percentile(z,10)<10:continue
            # Spatially separated held-out anchors must improve before applying.
            test=(tiles[:,0]+3*tiles[:,1])%5==0;train=~test
            if test.sum()<5 or train.sum()<20 or len(np.unique(tiles,axis=0))<6:continue
            centre,scale=np.median(x),np.std(x);xn=(x-centre)/scale
            A=np.c_[xn[train],np.ones(train.sum())]
            initial=np.linalg.lstsq(A,1/z[train],rcond=None)[0]
            fit=least_squares(lambda p:(A@p-1/z[train])*z[train],initial,loss='huber',f_scale=.03)
            denominator=xn*fit.x[0]+fit.x[1];pred=1/np.maximum(denominator,1e-6)
            error=float(np.median(abs(pred[test]-z[test])));baseline=float(np.median(abs(old[test]-z[test])))
            accepted=bool(fit.x[0]>0 and error<min(5.,baseline*.8))
            self.rows.append(dict(frame=frame,camera=k,anchors=len(x),heldout_median_error_m=error,baseline_error_m=baseline,accepted=accepted))
            if not accepted:continue
            den=(disp[k]-float(centre))/float(scale)*float(fit.x[0])+float(fit.x[1])
            depth=1/den.clamp(min=1e-6)
            # Preserve the near field and all directly measured LiDAR pixels.
            take=(dense[k]>30)&(lidar[k]<=0)&(depth>30)&(depth<260)&(den>0)
            result[k]=torch.where(take,depth,result[k])
        return result
