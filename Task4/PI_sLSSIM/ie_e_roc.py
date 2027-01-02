"""Exploratory paired bootstrap for matched-template ROC and negative tails."""
from pathlib import Path
import json,sys,numpy as np
from scipy.stats import rankdata
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text())
a=np.array([v['proj'] for i in range(0,256,8) for v in read(f'1_{i}')])[:,:2,:,[3,6]]
def stat(a):
    z=np.concatenate([a[:,:,0],a[:,:,1]],axis=1)
    auc=(rankdata(z,axis=1)[:,256:].mean(1)-128.5)/256
    neg=np.quantile(a[:,:,0],.95,axis=1)
    return np.stack([auc[:,0]-auc[:,1],neg[:,0]-neg[:,1]],1)
rng=np.random.default_rng(77909)
def rep():
    ix=np.stack([rng.choice(np.where(np.arange(256)//2%4==b)[0],(100,64)) for b in range(4)],axis=1)
    return stat(a[ix.reshape(100,256)])
point=stat(a[None])[0]
bounds=np.quantile(np.concatenate([rep() for _ in range(100)]),[.025,.975],axis=0)
print(point,bounds)
if '--archive' in sys.argv:
    with (p/'roc_boot.json').open('x',encoding='utf8') as f:json.dump(dict(point=point.tolist(),ci=bounds.tolist()),f)
