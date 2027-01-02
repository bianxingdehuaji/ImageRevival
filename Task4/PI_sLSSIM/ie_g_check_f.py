"""Retrospective F operating points for prior probes."""
from pathlib import Path
import json,numpy as np
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/contextf01'
def stack(t,n):
    return np.array([v['runs']['173'] for i in range(0,n,8) for v in json.loads((p/f'{t}_{i}.json').read_text())])
c=stack(0,512)
z=stack(1,256).reshape(256,3,2,2,8)
cut=np.array(json.loads((p/'cuts.json').read_text()))
np.testing.assert_array_equal(np.sort(c,0)[-25],cut)
for q in (cut,np.sort(z[:,:,0].reshape(-1,2,8),0)[-39]):
    print('FP TP per distance /768 columns physical RG5 relu native')
    print((z>q).sum((0,1))[:,:,[1,3,5,7]])
