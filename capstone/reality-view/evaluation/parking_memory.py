"""Display-only memory for static vehicles. Retain occluded tracks until clear rays refute them."""
import math
import numpy as np
import torch
from shared_model import lookup
from geometry640_vehicles import Body,paint_color
from loop_surface import texture

class ParkedSurfaces:
    def __init__(self):
        self.memory={}

    def update(self,state,policy):
        b=policy.bay
        if not b:return []
        dirs=state['dirs']
        z=state['ranges']
        p=state['origin']+dirs*z[...,None]
        valid=(p[...,2]>.23)&(p[...,2]<2.6)&(z>1)&(z<17)
        rgb,ok=lookup(state['pano'],dirs,state['focal'])
        rows=torch.cat([p[valid&ok],rgb[valid&ok]*255],1).cpu().numpy()
        rows[:,:2]=policy.world(rows[:,:2])
        along=rows[:,1]*policy.sign
        rows=rows[(along>b['entry']-.25)&(along<b['end']+.1)]
        slot=np.rint((rows[:,0]-b['x'])/b['width']).astype(int)
        output=[]
        co,sn=math.cos(policy.theta),math.sin(policy.theta)
        rot=np.array([[co,sn],[-sn,co]])
        for k in sorted(set(np.unique(slot)).union(self.memory)):
            if k==0:continue
            curr=rows[slot==k]
            if len(curr)<30:
                if k not in self.memory:continue
                # An empty slot must be supported by current rays passing
                # through the previously observed body, not a nearer return.
                center=np.median(np.concatenate(self.memory[k])[:,:2],axis=0)
                x,y=(center-[policy.x,policy.y])@rot
                y-=float(state['origin'][1])
                j=round(math.atan2(x,y)*z.shape[1]/(2*math.pi))
                i=int(np.clip(round((math.atan2(-.7,math.hypot(x,y))*4/math.pi+.5)*(len(z)-1)),1,len(z)-2))
                probe=z[i-1:i+2,torch.arange(j-2,j+3,device=z.device)%z.shape[1]]
                if (probe>math.hypot(x,y)+1.).sum()>8:
                    del self.memory[k]
                    continue
            # Do not add a car from line spacing alone. Require a measured
            # vehicle-sized cluster, and keep weak partial returns for tracking.
            if k not in self.memory and (len(curr)<100 or np.ptp(curr[:,0])<1.22 or np.ptp(curr[:,1])<1.55):continue
            queue=self.memory.setdefault(k,[])
            if len(curr)>=30:queue.append(curr[::max(1,len(curr)//200)])
            if len(queue)>48:queue.pop(0)
            pts=np.concatenate(queue)
            lo,hi=np.percentile(pts[:,:3],[.4,99.6],axis=0)
            w,l,h=hi-lo
            h=hi[2]
            if not 1.22<w<2.55 or not 1.02<h<2.35 or l>5.9:continue
            width=np.clip(w+.03,1.68,2.17)
            length=np.clip(max(l+.16,2.07*width),3.5,5.6)
            center=(lo[:2]+hi[:2])*.5
            center[1]=.6*center[1]+.4*policy.sign*(b['entry']+b['end'])/2
            belt=pts[(pts[:,2]>.27*h)&(pts[:,2]<.75*h),3:]
            paint=paint_color([belt if len(belt) else pts[:,3:]])
            high=pts[pts[:,2]>.82*h,1]-center[1]
            sign=-1 if np.mean(high)>0 else 1
            a,d=np.percentile(sign*high/length,[3,97])
            vehicle=dict(size=[length,width,h],color=paint,cabin=[np.clip(a,-.44,-.19),np.clip(d,.14,.36)],bike=False)
            obj=Body()
            obj.build(vehicle)
            xyz=np.asarray(obj.triangles,np.float32)
            xyz[...,:2]=(xyz[...,:2]@np.array([[0,sign],[-sign,0]])+center-[policy.x,policy.y])@rot
            colors=texture(vehicle,pts,xyz,np.asarray(obj.colors,float))
            output.append((xyz,colors))
        return output
