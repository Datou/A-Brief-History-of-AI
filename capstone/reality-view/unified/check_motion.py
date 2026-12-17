"""Ownership conservation, crowd separation, motion observability and source holdouts."""
import copy
import argparse
import tempfile
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from data import REVISION, assign, atomic_save
from motion import (REVISION as MOTION_REVISION, fragment_compatible, matrix,
                    merge_ownership, register_sources, rigid_fit, strict_tracks)
from train import read_episode


def track(identity,frames,x,y=0.,yaw=0.,l=3.6):
    return {'id':identity,'cls':'vehicle','frames':list(frames),'x':list(x),
            'y':[y]*len(frames),'yaw':[yaw]*len(frames),'speed':[1.]*len(frames),
            'moving':True,'nobs':len(frames),'observed_frames':list(frames),
            'l':l,'w':2.,'h':1.5}


def body():
    a,b=np.meshgrid(np.linspace(-1.5,1.5,24),np.linspace(.2,1.4,12))
    side=np.stack([a.ravel(),np.full(a.size,-.8),b.ravel()],-1)
    front=side[:,[1,0,2]].copy();front[:,0]=1.5;front[:,1]*=.5
    back=side.copy();back[:,1]=.8
    points=np.concatenate([side,front,back])
    colors=np.stack([(points[:,0]+2)/4,points[:,2]/2,np.full(len(points),.3)],-1)
    return points,colors


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--clip');ap.add_argument('--frame',type=int,default=67)
    args=ap.parse_args();torch.set_num_threads(1)
    a=track(1,range(4),range(4));b=track(2,range(4,8),range(4,8))
    assert fragment_compatible(a,b,1.)
    wrong=copy.deepcopy(b);wrong['l']=11.
    assert not fragment_compatible(a,wrong,1.), 'A small fragment must not be stitched blindly into a long body'
    reverse=copy.deepcopy(b);reverse['x']=list(range(7,3,-1))
    assert not fragment_compatible(a,reverse,1.)
    assert len(strict_tracks({'tracks':[a,b]},1.,True))==1
    ambiguous=copy.deepcopy(b);ambiguous['id']=3;ambiguous['x']=[x+.1 for x in b['x']]
    assert len(strict_tracks({'tracks':[a,b,ambiguous]},1.,True))==3
    print('PASS: compatible fragments link; incompatible bodies, motion and ambiguous links stay separate')

    xx,yy,zz=np.meshgrid(np.linspace(-2.,2.,81),np.linspace(-.7,.7,15),np.linspace(.2,1.2,11))
    points=np.stack([xx.ravel(),yy.ravel(),zz.ravel()],-1)
    frames=[0,1,3,4]
    left=track(10,range(5),[-.5]*5);right=track(11,range(5),[.5]*5)
    clouds=[points.copy() for _ in frames];owners=[assign(p,[left,right],f) for p,f in zip(clouds,frames)]
    merged,events=merge_ownership([left,right],frames,clouds,owners,2)
    assert len(merged)==1 and len(events)==1
    for f,p,old in zip(frames,clouds,owners):
        new=assign(p,merged,f)
        assert np.array_equal(old>=0,new>=0), 'Merging must conserve both fragments, including thin parts'
    adjacent=track(12,range(5),[.5]*5,y=2.5)
    _,events=merge_ownership([left,adjacent],frames,clouds,[assign(p,[left,adjacent],f) for p,f in zip(clouds,frames)],2)
    assert not events, 'Adjacent same-speed traffic must not merge'
    opposing=copy.deepcopy(right);opposing['yaw']=[np.pi]*5
    _,events=merge_ownership([left,opposing],frames,clouds,[assign(p,[left,opposing],f) for p,f in zip(clouds,frames)],2)
    assert not events,'Touching oncoming vehicles must not merge'
    print('PASS: split body keeps union of measured points; adjacent traffic stays separate')

    reference,color=body();perturb=matrix([.18,-.12,.06])
    source=reference@perturb[:3,:3].T+perturb[:3,3]
    T,valid=rigid_fit(source,color,reference,color)
    aligned=source@T[:3,:3].T+T[:3,3]
    before=np.median(cKDTree(reference).query(source)[0]);after=np.median(cKDTree(reference).query(aligned)[0])
    assert valid and after<before*.5,(before,after)
    plane=reference[:288];T,valid=rigid_fit(plane+np.array([.2,0.,0.]),color[:288],plane,color[:288])
    assert abs(T[0,3])<.005,'A flat surface must not invent tangential motion'
    print('PASS: rigid pose recovery; planar aperture ambiguity stays at the motion prior')

    frames=[0,2,6,8];jitter={0:-.1,2:.2,6:-.15,8:.15}
    actor=track(1,range(9),[f*.1+jitter.get(f,.4) for f in range(9)])
    clouds=[reference+np.array([f*.1,0.,0.]) for f in frames]
    colors=[color.copy() for _ in frames];owners=[np.zeros(len(reference),int) for _ in frames]
    poses,target,event=register_sources(actor,frames,clouds,colors,owners,0,4)
    assert event['accepted'],event
    changed=copy.deepcopy(actor);changed['x'][4]=1000.
    poses2,target2,_=register_sources(changed,frames,clouds,colors,owners,0,4)
    assert np.allclose(target,target2) and all(np.allclose(poses[f],poses2[f]) for f in frames)
    order=[3,0,2,1]
    shuffled,shuffled_target,_=register_sources(actor,[frames[i] for i in order],[clouds[i] for i in order],
                                               [colors[i] for i in order],[owners[i] for i in order],0,4)
    assert np.allclose(target,shuffled_target) and all(np.allclose(poses[f],shuffled[f]) for f in frames)
    person=dict(actor,cls='pedestrian')
    _,_,event=register_sources(person,frames,clouds,colors,owners,0,4)
    assert not event['accepted'],'Do not force rigid limb alignment onto people'
    print('PASS: independent source holdout, target-pose independence of accepted alignment, nonrigid people preserved')
    bad=copy.deepcopy(actor);bad['x'][6]+=2.
    from unittest.mock import patch
    from motion import rigid_fit as real_fit
    def reject_outlier(points,*args):
        # Simulate a local registration basin that cannot reach the outlier;
        # independent source interpolation still has to repair it correctly.
        return (np.eye(4),False) if points[:,0].mean()<-1. else real_fit(points,*args)
    with patch('motion.rigid_fit',side_effect=reject_outlier):
        poses,target,event=register_sources(bad,frames,clouds,colors,owners,0,4)
    assert event['accepted'] and 6 in event['source_pose_repairs'],event
    canonical=(clouds[2]-poses[6][:3,3])@poses[6][:3,:3]
    predicted=canonical@target[:3,:3].T+target[:3,3]
    assert np.linalg.norm(predicted.mean(0)-(reference.mean(0)+[.4,0.,0.]))<.05
    print('PASS: source holdout repairs a meter-scale source-pose outlier before target interpolation')
    quiet=track(1,range(9),[f*.1+.002*np.sin(f) for f in range(9)])
    poses,target,event=register_sources(quiet,frames,clouds,colors,owners,0,4)
    assert not event['accepted'],'Millimeter-scale improvements must not move an already supported actor'
    assert np.allclose(target,matrix([quiet['x'][4],0.,0.]))
    from motion import _graph_transforms
    expected={0:matrix([.2,.1,.05]),1:np.eye(4),2:matrix([-.1,.3,-.03])}
    edges={(i,j):(np.linalg.inv(expected[j])@expected[i],1.) for i in expected for j in expected if i!=j}
    transforms=_graph_transforms([0,1,2],1,edges)
    assert all(np.allclose(transforms[i],expected[i]) for i in expected),'Rigid frame composition order is wrong'
    assert set(_graph_transforms([0,1],1,edges))=={0,1},'Held-out sources must not enter the pose graph'
    print('PASS: source-resolution confidence and held-out rigid-frame graph composition')
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'stale.pt'
        atomic_save({'revision':REVISION,'motion_consistency':True,'motion_revision':MOTION_REVISION,
                     'motion_code_hash':'stale'},path)
        try:
            read_episode({'path':str(path)})
            raise AssertionError('Stale motion-policy cache accepted')
        except ValueError as error:
            assert 'motion policy' in str(error)
    print('PASS: changed motion-policy code invalidates cached geometry')
    if args.clip:
        import motion
        from data import make_episode
        def deny(t,fs,*unused):
            source={f:matrix(motion.at(t,f)) for f in fs if motion.at(t,f) is not None}
            return source,matrix(motion.at(t,args.frame)),{'track':t['id'],'accepted':False,
                'reason':'injected unsupported motion','source_resolution':.05,
                'source_holdouts':[{'before':[1.,1.,1.],'after':[2.,2.,2.]}]}
        with patch('motion.register_sources',side_effect=deny):
            rolled=make_episode(args.clip,args.frame,source_offsets=(-2,-1,1,2),
                                include_stationary=True,actor_textures=True,motion_consistency=True)
            with patch('motion.merge_ownership',side_effect=lambda tracks,*unused:(tracks,[])):
                separate=make_episode(args.clip,args.frame,source_offsets=(-2,-1,1,2),
                                      include_stationary=True,actor_textures=True,motion_consistency=True)
        assert rolled['motion_diagnostics'].get('rolled_back_merges'),'Fixture did not exercise merge rollback'
        for key in ('xyz','rgb','seen','spacing','group','kind','dims','neighbors','transform','actor_source_transform','actor_source_alive'):
            assert torch.equal(rolled[key],separate[key]),f'Failed fusion changed retained source input: {key}'
        print('PASS: unsupported real-clip fusion rolls back to identical separate-body source inputs')


if __name__=='__main__':main()
