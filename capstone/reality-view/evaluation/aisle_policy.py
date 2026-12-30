"""Search either side of a straight aisle, stop, then reverse around a quarter circle."""
import math
import numpy as np
import torch
from parking_policy import Parking,returns
from shared_model import lookup

@torch.inference_mode()
def scan(s):
    # Warp both sides of the six-camera panorama to a metric ground grid.
    depth=torch.arange(3.5,13,.04,device=s['pano'].device)
    y=torch.arange(-5,5,.04,device=depth.device)
    u,d=torch.meshgrid(y,depth,indexing='ij')
    x=torch.cat([-d,d],1)
    rays=torch.stack([x,torch.cat([u,u],1),torch.full_like(x,.012)],2)-s['origin']
    rgb,ok=lookup(s['pano'],rays,s['focal'])
    lo=rgb.amin(2)
    mask=(ok&(lo>.56)&(rgb.amax(2)-lo<.16)).cpu().numpy()
    for side,m in zip((1,-1),np.hsplit(mask,2)):
        # Longitudinal peaks of white paint, with gaps allowed for occlusion.
        active=np.flatnonzero(m.sum(1)>=55)
        ridges=[]
        for group in np.split(active,np.where(np.diff(active)>1)[0]+1):
            if not 1<=len(group)<=9:continue
            indices=np.flatnonzero(m[group].sum(0)>=max(1,len(group)//2))
            # The far side of a raised curb can also project as white.
            # Bound each line by its longest continuous run of paint,
            # allowing up to 24 cm of small gaps in the camera warp.
            parts=np.split(indices,np.flatnonzero(np.diff(indices)>7)+1)
            indices=max(parts,key=len)
            if len(indices)<45:continue
            ridges.append((float(-5+.04*group.mean()),float(3.5+.04*indices[0]),float(3.5+.04*indices[-1])))
        yield side,ridges


STOP=dict(steer=0.,throttle=0.,brake=.65)

def find(s,cloud,bev,x):
    for side,lines in scan(s):
        for a,b in zip(lines,lines[1:]):
            mid=(a[0]+b[0])/2
            width=b[0]-a[0]
            entry=(a[1]+b[1])/2
            end=min(a[2],b[2])
            if abs(mid)>2.8 or not 2.65<width<3.8 or not 5.1<end-entry<7.2:continue
            def occupied(p):
                d=-p[:,0]*side
                return ((d>entry-.45)&(d<end-.3)&(abs(p[:,1]-mid)<width/2-.15)).sum()
            if occupied(cloud)>=4 or occupied(bev)>=3:continue
            # Require ground returns across the stall as positive free evidence.
            p=s['origin']+s['dirs']*s['ranges'][...,None]
            ground=(abs(p[...,2])<.08)&(abs(p[...,1]-mid)<width*.38)
            far=-p[...,0]*side
            if int((ground&(far>entry+3)&(far<end)).sum())<15:continue
            return dict(x=x+mid,width=width,entry=entry,end=end,side=side)

def actuator(speed,remain,gear,stick):
    goal=min(2.15 if gear>0 else 1.65,math.sqrt(max(0,1.65*(remain-.06))),1.8*remain)
    a=np.clip(2.4*(goal-abs(speed)),-1.7,1.3)
    return dict(steer=float(stick),throttle=float(gear*max(0.,a+.16)/(2.5 if gear<0 else 7.)),
                brake=float(max(0.,-a-.38)/8.))

class Aisle(Parking):
    # In this odometry frame x runs down the aisle, y points to the left.
    def __init__(self):
        super().__init__(1)
        self.theta=math.pi/2
        self.votes=[]
        self.reverse=False
        self.pause=0
        self.dist=0.
        self.radius=3.65
        self.limit=15.

    def curve(self,d):
        r=self.radius
        a=np.minimum(d/r,math.pi/2)
        return np.stack([self.bay['x']+r*(1-np.sin(a)),
            self.sign*(r*(1-np.cos(a))+np.maximum(0.,d-r*math.pi/2))],-1)

    def step(self,s,frame):
        speed=frame['can']['speed']
        if self.prev:
            dt=frame['t']-self.prev['t']
            # The simulator applies speed and heading at the end of each physics substep.
            ds=dt*(.375*self.prev['can']['speed']+.625*speed)
            turn=-dt*frame['can']['yawRate']
            self.x+=ds*math.sin(self.theta+.625*turn)
            self.y+=ds*math.cos(self.theta+.625*turn)
            self.theta+=turn
            if self.reverse:self.dist-=ds
        self.prev=frame
        pts,bev=returns(s)
        if not self.bay:
            guess=find(s,pts,bev,self.x)
            if not guess or self.votes and (self.votes[-1]['side']!=guess['side'] or abs(self.votes[-1]['x']-guess['x'])>.22):
                self.votes=[]
            if guess:self.votes.append(guess)
            if len(self.votes)>=3:
                self.sign=guess['side']
                self.bay={k:float(np.median([v[k] for v in self.votes])) for k in guess}
        # Retain brake until the end of a request once an obstacle is detected.
        for p in (pts,bev):
            ahead=p[:,1]*(-1 if self.reverse else 1)
            if ((abs(p[:,0])<1.04)&(ahead>2.)&(ahead<2.6+.6*abs(speed))).sum()>=4:self.done=True
        if self.done:return 'obstacle',STOP,[]
        if not self.reverse:
            target=self.bay['x']+self.radius if self.bay else self.limit
            remain=target-self.x
            if remain>.09:
                d=np.linspace(0,min(6,remain),27)
                return ('stage' if self.bay else 'search'),actuator(speed,remain,1,0.),np.stack([d*0,d],1).tolist()
            if not self.bay:return 'no_clear_bay',STOP,[]
            if abs(speed)<.01:self.pause+=1
            if self.pause<4:return 'shift',dict(STOP,steer=-.86*self.sign),[]
            self.reverse=True
        r=self.radius
        length=r*math.pi/2+(self.bay['entry']+self.bay['end'])/2-r
        remaining=length-self.dist
        if remaining<.09:
            self.settled+=int(abs(speed)<.01)
            return 'parked' if self.settled>=3 else 'braking',STOP,[]
        c,sn=math.cos(self.theta),math.sin(self.theta)
        def local(d):
            return (self.curve(d)-[self.x,self.y])@np.array([[c,sn],[-sn,c]])
        dx,dy=local(self.dist+1.7)
        wheel=np.clip(math.atan(2.7*2*dx/max(.15,dx*dx+dy*dy))/.95,-1,1)
        stick=math.copysign((math.sqrt(.04+3.2*abs(wheel))-.2)/1.6,wheel)
        path=local(np.linspace(self.dist,min(length,self.dist+7),36))
        return ('turn' if self.dist<r*math.pi/2 else 'insert'),actuator(speed,remaining,-1,stick),path.tolist()

