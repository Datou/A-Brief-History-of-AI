"""Evaluation only. Verify frozen student pixels before simulator replay."""
import json
from scene_blind import OUT,BLIND,TEST_FRAMES,TEST_YAWS,fingerprint
from prior_reference import replay


def check():
    info=json.loads((OUT/'frozen.json').read_text())
    for f,h in info['sha256'].items():
        assert fingerprint(OUT/f)==h,f


if __name__=='__main__':
    check()
    folder=OUT/'reference'
    records=[r for name in BLIND for yaw in TEST_YAWS for r in
             replay(name,yaw,5189,output=folder,extra_root=OUT,indices=TEST_FRAMES)]
    (folder/'visibility.json').write_text(json.dumps(records,indent=2))
