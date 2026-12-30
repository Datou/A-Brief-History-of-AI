"""Regression checks for the frozen blind set and the post-render interface."""
import json
import torch
import numpy as np
from unittest.mock import patch
from shared_model import Clip
from drive_review import check
from drive_replay import Replay,DEFAULT,live,Driver,ROOT,HEIGHT
from drive_surface import overlay
from types import SimpleNamespace

def test_drive_view():
    rows=check()
    assert len(rows)==16
    clip=Clip(DEFAULT)
    with Driver() as driver:
        run=Replay(driver,clip)
        first=run.get(18,23,'road',True,HEIGHT)
        assert run.plan['debug']['reason']=='cruise'
        layer=run.layers[0].clone()
        # Toggle elevation and the entire HUD without a new sensor query.
        raised=run.get(18,23,'road',True,.85)
        assert torch.equal(first[0],raised[0]) and torch.equal(first[1],raised[1])
        assert not torch.equal(first[2],raised[2])
        assert torch.equal(layer,run.layers[0])
        assert torch.equal(overlay(23,run.layers)[0],first[1])
        assert torch.equal(run.view.state['drive'],run.drive)
        assert run.enc.misses==3
        # At rest an expired BEV must not create a moving ribbon.
        stale=driver.plan(run.drive,dict(t=5.,can=dict(speed=0.)),age=1.)
        assert stale['debug']['reason']=='stale-bev'
        assert not overlay(23,run.layers,stale)[2].any()
        run.get(36,23,'road',True,HEIGHT)
        assert run.plan['debug']['reason']=='obstacle' and run.plan['action']['speeds'][-1]==0.
        assert run.plan['action']['trajectory'][-1][1]<3.
        run.get(55,23,'road',True,HEIGHT)
        assert run.plan['debug']['reason']=='cruise'
        # Exercise keyboard switching without creating any windows.
        seen=[]
        keys=iter(map(ord,'eeewcq'))
        with patch.multiple('cv2',namedWindow=lambda *a:None,setMouseCallback=lambda *a:None,
              setWindowTitle=lambda *a:None,imshow=lambda t,i:seen.append(i),waitKey=lambda n:next(keys),
              getWindowProperty=lambda *a:1,destroyAllWindows=lambda:None):
            live(run,SimpleNamespace(start=55,yaw=23,mode='road',height=HEIGHT,paused=True))
        assert len(seen)==6 and np.array_equal(seen[0],seen[3])
        assert not np.array_equal(seen[0],seen[1]) and not np.array_equal(seen[1],seen[2])
    print('Drive and RV checks passed')

if __name__=='__main__':test_drive_view()
