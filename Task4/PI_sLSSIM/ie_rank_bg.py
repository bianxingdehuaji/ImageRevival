"""Post-hoc equal false counts per stratum. No tuning on positives."""
from pathlib import Path
import json,numpy as np,sys
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text(encoding='utf8'))
rows=[r for t in (1,2) for g in range(4) for k in range(4) for r in read(f'{t}_{g}_{k}')]
a=np.array([r['score'][:2] for r in rows])[:,:,0,0]
xy=np.array([r['xy'] for r in rows])
loc=np.linalg.norm(a[:,1,:,1:3]-xy[:,None],axis=-1)<=10
result={}
for name,ix in [('global',np.zeros(512,int)),('background',np.arange(512)//64%4),('exposure',np.arange(512)//16%4)]:
    fp=np.zeros_like(loc);hit=np.zeros_like(loc)
    for b in np.unique(ix):
        u=ix==b
        c=np.sort(a[u,0,:,0],axis=0)[-(24//len(np.unique(ix))+1)]
        fp[u]=a[u,0,:,0]>c
        hit[u]=(a[u,1,:,0]>c)&loc[u]
    assert np.all(fp.sum(0)==24)
    result[name]=dict(hit=hit.sum(0).tolist(),bybg=hit.reshape(2,4,64,-1).sum((0,2)).tolist(),fpbg=fp.reshape(2,4,64,-1).sum((0,2)).tolist())
    print(name,hit.sum(0))
if '--archive' in sys.argv:
    with (p/'strata.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=1)
