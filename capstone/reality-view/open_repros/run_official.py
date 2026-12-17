"""Official AV2 baseline: no project sensor, pose, box or camera adapters.

Only local weight resolution, bounded tick count, and Windows compatibility.
Native CUDA is required; failure is not silently treated as a successful run.
"""
import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys

ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True)
ap.add_argument('--ticks',type=int,default=70);ap.add_argument('--parity',action='store_true')
ap.add_argument('--depth-batch',type=int,default=0,help='0 = unchanged batch; >0 = memory-only microbatch ablation')
args=ap.parse_args();root=Path(args.root).resolve();repo=root/'open-reality-view';out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
if os.name=='nt':
    os.environ['VSLANG']='1033'
    from setuptools._distutils._msvccompiler import _get_vc_env
    os.environ.update({k.upper():v for k,v in _get_vc_env('x64').items()})
    os.environ['DISTUTILS_USE_SDK']='1'
    os.environ['CUDA_HOME']='C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8'
else:os.environ['CUDA_HOME']='/home/datou/cuda-12.4'
os.environ['PATH']=os.environ['CUDA_HOME']+'/bin'+os.pathsep+os.environ['PATH']
os.environ['MAX_JOBS']='2';os.environ['RV_GPU_MEM_FRAC']='0.75';os.environ['RV_THERMAL']='0'
if os.name!='nt':os.environ['RV_MIN_FREE_GB']='4'
os.environ.pop('RV_NO_CUDA_KERNELS',None)
sys.path.insert(0,str(repo))
import torch
from rv import cuda_kernels
assert cuda_kernels.available(torch.device('cuda')),'Original CUDA kernel compilation failed'
log=root/'av2/d5fa4d54-74ba-369c-a758-636441ad7f07'
if args.parity:
    import pytest
    os.environ['RV_TEST_LOG']=str(log)
    raise SystemExit(pytest.main([str(repo/'tests/test_cuda_kernels.py'),'-q','-s']))
import cv2
import yaml
import huggingface_hub
download=huggingface_hub.snapshot_download
huggingface_hub.snapshot_download=lambda model,*a,**kw:str(root/'models/difix') if model=='nvidia/difix' else download(model,*a,**kw)
from rv.generator import difix_refiner
base=difix_refiner.DifixRefiner
class UncompiledDifix(base):
    def __init__(self,*a,**kw):super().__init__(*a,fast=False,**kw)
difix_refiner.DifixRefiner=UncompiledDifix
if args.depth_batch:
    from rv.encoder.mono_fusion import MonoDepthFusion
    infer=MonoDepthFusion.relative_disparity
    def microbatch(self,images):return torch.cat([infer(self,x) for x in images.split(args.depth_batch)],0)
    MonoDepthFusion.relative_disparity=microbatch
import faulthandler,signal
if not hasattr(signal,'SIGUSR1'):signal.SIGUSR1=0;faulthandler.register=lambda *a,**kw:None
cv2.destroyAllWindows=lambda:None
spec=importlib.util.spec_from_file_location('official_orv',repo/'scripts/run_live.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
compose=module.compose
def save_frame(fs,bgr,hud,layout):
    cv2.imwrite(str(out/f'official-{fs.tick_idx:05d}.png'),bgr)
    return compose(fs,bgr,hud,layout)
module.compose=save_frame;module.make_run_dir=lambda name,cfg:out
cfg=yaml.safe_load((repo/'configs/reality_view_av2.yaml').read_text())
cfg.update(log_path=str(log),depth_fusion=str(root/'models/depth-large'),max_ticks=args.ticks)
config=out/'config.yaml';config.write_text(yaml.safe_dump(cfg))
sys.argv=['run_live.py','--config',str(config),'--headless','--tour','--no_record','--dump',str(out/'dump')]
try:
    module.main()
except BaseException:
    import traceback
    (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
    raise
(out/'protocol.json').write_text(json.dumps(dict(official_data=True,sensor_adapter=False,native_cuda=True,
    config='reality_view_av2.yaml',depth_model='Depth Anything V2 Large',depth_long_side=1036,
    depth_microbatch=args.depth_batch,torch_compile=False,peak_cuda_allocated_gb=torch.cuda.max_memory_allocated()/1e9),indent=2))
