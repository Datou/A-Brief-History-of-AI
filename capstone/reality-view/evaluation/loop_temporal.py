"""Paired sensor replay and deterministic step tests of time-dependent obstacle release."""
from loop_run import Stable,Driver,BASE,Clip,OUT,StreamEncoder,changes,dump
import torch
import json

@torch.inference_mode()
def test():
    with Stable() as driver:
        def tick(t,dist=None,age=0):
            grid=torch.zeros((2,256,256),dtype=torch.uint8)
            if dist is not None:grid[1,128-dist*4,125:131]=2
            return driver.plan(grid,dict(t=t,can=dict(speed=0)),age)
        assert tick(0)['debug']['obstacle_m'] is None
        assert tick(.2,8)['debug']['obstacle_m']<9
        assert tick(.4)['debug']['obstacle_m']<9
        assert tick(.6,25)['debug']['obstacle_m']<9
        assert tick(.8,25)['debug']['obstacle_m']>20
        assert tick(1,6)['debug']['obstacle_m']<7
        assert tick(1.2,age=.7)['controls']['brake']==1
        assert tick(0)['debug']['obstacle_m'] is None
    enc=StreamEncoder()
    clip=Clip(OUT/'people/aligned-482321-city')
    records=[]
    with Stable() as driver,Driver() as old:
        for i in range(4,clip.n):
            state=enc.encode(clip,i,'day')
            p=driver.plan(state['drive'],clip.idx['frames'][i])
            prev=old.plan(state['drive'],clip.idx['frames'][i])
            d=p['debug']
            records.append(dict(frame=i,raw=d['observed']!=None,stable=d['obstacle_m']!=None,
                previous=prev['debug']['obstacle_m'] is not None,hit=d['observed'],held=d['obstacle_m']))
    counts={key:changes(records,key) for key in ('previous','raw','stable')}
    print(counts,flush=True)
    dump(BASE/'release-test.json',dict(counts=counts,rows=records))

if __name__=='__main__':test()
