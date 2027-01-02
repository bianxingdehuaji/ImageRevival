"""Audit paired gating controls, pre-clipping outputs only."""
from pathlib import Path
import sqlite3,json,hashlib
import numpy as np
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/probegate01'
def read(fn):
    return json.loads((p/fn).read_text(encoding='utf8'))
meta=read('complete.json')
pr=read('protocol.json')
assert hashlib.sha256(Path(__file__).with_name('ie_gate.py').read_bytes()).hexdigest()==pr['script']
data=[read(x.name) for x in sorted(p.glob('pair??_?.json'))]
metrics=[(meta['ids'][str(i)],s,*v) for z in data for i,s,*v in z['metrics']]
with sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True) as con:
    actual=con.execute('SELECT run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics').fetchall()
assert len(actual)==len(metrics)==len(set(actual))==1296 and set(actual)==set(metrics)
print('DB exact',meta,'err',max(y['err'] for x in data for y in x['net'].values()))
np.set_printoptions(precision=5,suppress=True)
for n,ids in pr['ids'].items():
    net=[[x['net'][str(i)] for x in data] for i in ids]
    z=np.array([[x['scores'] for x in seed] for seed in net])
    print(n,'cross',np.mean([[x['crossing'] for x in seed] for seed in net],axis=(0,1)))
    print('repeat G C P L, clean G C, null power; C>native object count; C by seed')
    for i,name in enumerate(pr['cases']):
        v=z[:,:,i]
        print(name,np.r_[v[:,:,0].mean((0,1)),v[:,:,1,:2].mean((0,1)),v[:,:,2,2].mean()],
              ((v[:,:,0,1]-z[:,:,0,0,1]).reshape(3,18,2).mean((0,2))>0).sum(),v[:,:,0,1].mean(1))
