"""Read-only endpoint tracing of the pinned upstream geometry implementation."""
import inspect
from pathlib import Path
import sys

import numpy as np
import torch


class GeometryTrace:
    def __init__(self,source_class,out):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True);self.lines={};self.done=set()
        fn=source_class._camera_gaussians;source,start=inspect.getsourcelines(fn)
        tags=[('lidar_projected','self._lap("lidar_proj")'),('sky_color','jj = torch.arange'),
            ('mono_fused','self._lap("colour_depth_ai")'),('mono_edges','D_lidar = self._densify'),
            ('valid_pixels','ci, gi, gj = torch.nonzero')]
        for name,needle in tags:
            found=[start+i for i,s in enumerate(source) if needle in s]
            assert len(found)==1,(name,found)
            self.lines[found[0]]=name
        self.file=fn.__code__.co_filename

    def save(self,name,local):
        if name in self.done:return
        self.done.add(name);data={}
        for key in ('D','lid','dense','D_lidar','from_ai','sky','valid','ci','gi','gj','pw','rgb','radius','box','st'):
            value=local.get(key)
            if torch.is_tensor(value):data[key]=value.detach().cpu().numpy().copy()
        np.savez_compressed(self.out/f'{name}.npz',**data)

    def trace(self,frame,event,arg):
        if event=='call':
            if frame.f_code.co_filename==self.file and frame.f_code.co_name in ('_camera_gaussians','update'):return self.trace
            return None
        if event=='line' and frame.f_lineno in self.lines:self.save(self.lines[frame.f_lineno],frame.f_locals)
        if event=='return':
            if frame.f_code.co_name=='_camera_gaussians':self.save('emitted',frame.f_locals)
            elif frame.f_code.co_name=='update':self.save('static_selected',frame.f_locals)
        return self.trace

    def call(self,fn,*args,**kwargs):
        previous=sys.gettrace();sys.settrace(self.trace)
        try:return fn(*args,**kwargs)
        finally:sys.settrace(previous)
