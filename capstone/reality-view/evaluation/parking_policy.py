"""Local straight-aisle parking. No map, slot coordinates, actor IDs or poses."""
import numpy as np
import cv2,math
from shared_model import lookup,G,N

def lines(s,sign):
    # Inverse perspective map of one calibrated camera. Long paint ridges
    # identify bay sides, including the parts hidden below the sensor later.
    c=0 if sign>0 else 3
    rgb=s['pano'][:,:,c*480:(c+1)*480].permute(1,2,0).cpu().numpy()
    y,x=np.mgrid[4:16:.025,-5:5:.025].astype(np.float32)
    ahead=y-sign*float(s['origin'][1])
    u=239.5+sign*x*s['focal']/ahead
    v=143.5+float(s['origin'][2]-.012)*s['focal']/ahead
    image=cv2.remap(rgb,u,v,cv2.INTER_LINEAR)
    white=(image.min(2)>.58)&(np.ptp(image,axis=2)<.17)&(u>=0)&(u<479)
    mask=cv2.morphologyEx(white.astype('uint8'),cv2.MORPH_CLOSE,np.ones((9,1),np.uint8))
    n,l,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((84,1),np.uint8)))
    found=[]
    for i,(left,top,w,h,area) in enumerate(stats[1:],1):
        if not 2<=w<=14 or h<100:continue
        sel=l==i
        found.append((float(np.median(x[sel])),float(y[sel].min()),float(y[sel].max())))
    return sorted(found)

def returns(s):
    r=s['ranges']
    p=s['origin']+s['dirs']*r[...,None]
    sel=(r>1)&(p[...,2]>.20)&(p[...,2]<2.6)&(r<19)
    pts=p[sel][:,:2].cpu().numpy()
    y,x=np.where(s['drive'][1].cpu().numpy()==2)
    return pts,np.stack([(x+.5-N/2)*G,(N/2-y-.5)*G],1)

def find_bay(s,sign):
    ridges=lines(s,sign)
    cloud,bev=returns(s)
    candidates=[]
    for (left,base,end),(right,base2,end2) in zip(ridges,ridges[1:]):
        x=(left+right)/2
        width=right-left
        entry=max(base,base2)
        last=min(end,end2)
        if abs(x)>1.65 or not 2.65<width<3.85 or not 4.9<last-entry<7.2:continue
        def count(p):
            d=p[:,1]*sign
            return int(((d>entry-.65)&(d<last-.15)&(abs(p[:,0]-x)<width/2-.14)).sum())
        if count(cloud)>=5 or count(bev)>=3:continue
        candidates.append(dict(x=x,entry=entry,end=last,width=width))
    return min(candidates,key=lambda b:abs(b['x']),default=None),ridges

class Parking:
    def __init__(self,sign):
        self.sign=sign
        self.x=self.y=self.theta=0.
        self.prev=None
        self.bay=None
        self.done=False
        self.ridges=[]
        self.settled=0

    def world(self,xy):
        c,s=math.cos(self.theta),math.sin(self.theta)
        return xy@np.array([[c,-s],[s,c]])+[self.x,self.y]

    def path(self,d):
        u=np.clip(d/(self.bay['entry']-.8),0,1)
        x=self.bay['x']*u*u*(3-2*u)
        return np.stack([x,self.sign*d],-1)

    def step(self,s,frame):
        speed=frame['can']['speed']
        if self.prev:
            dt=frame['t']-self.prev['t']
            dist=.5*(speed+self.prev['can']['speed'])*dt
            turn=-frame['can']['yawRate']*dt
            self.x+=dist*math.sin(self.theta+turn*.5)
            self.y+=dist*math.cos(self.theta+turn*.5)
            self.theta+=turn
        else:
            self.bay,self.ridges=find_bay(s,self.sign)
        self.prev=frame
        stop=dict(steer=0.,throttle=0.,brake=.65)
        if not self.bay:
            return 'no_clear_bay',stop,[]
        b=self.bay
        d=self.y*self.sign
        target=(b['entry']+b['end'])/2
        remaining=target-d
        coast=abs(speed)
        pts,bev=returns(s)
        def risk(p):
            a=p[:,1]*self.sign
            return int(((a>1.85)&(a<2.65+coast*.65)&(abs(p[:,0])<1.05)).sum())
        if risk(pts)>4 or risk(bev)>2:
            self.done=True
        if self.done:return 'obstacle',stop,[]
        if remaining<.11:
            self.settled+=int(coast<.03)
            return 'parked' if self.settled>=3 else 'braking',stop,[]
        # Pursuit in signed body coordinates works in either gear.
        c,sn=math.cos(self.theta),math.sin(self.theta)
        rot=np.array([[c,sn],[-sn,c]])
        dx,dy=(self.path(d+2.35)-[self.x,self.y])@rot
        k=2*dx/max(.1,dx*dx+dy*dy)
        wheel=np.clip(math.atan(2.7*k)/.95,-.85,.85)
        stick=math.copysign((math.sqrt(.04+3.2*abs(wheel))-.2)/1.6,wheel)
        desired=min(1.62,math.sqrt(max(0,1.55*(remaining-.08))),1.65*remaining)
        accel=np.clip(2.4*(desired-coast),-1.65,1.18)
        throttle=self.sign*max(0.,accel+.16)/(2.5 if self.sign<0 else 7.)
        brake=max(0.,-accel-.38)/8.
        path=(self.path(np.linspace(d,min(d+6,target),31))-[self.x,self.y])@rot
        return ('align' if d<b['entry']-2 else 'insert'),dict(steer=stick,throttle=throttle,brake=brake),path.tolist()
