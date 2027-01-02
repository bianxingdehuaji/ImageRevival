"""Exploratory decomposition from archived scores only. No tuning."""
from pathlib import Path
import numpy as np
import json,sys
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(t):return json.loads((p/(t+'.json')).read_text(encoding='utf8'))
pr=read('protocol')
r=read('summary')
def load(t,n):return [z for b in range(4) for i in range(0,n,8) for z in read(f'{t}_{b}_{i}')]
c=load(0,96)
a=load(1,128)
xy=np.array([z['xy'] for z in a])
pc=np.array([z['proposals'][0] for z in c])
q=np.array([z['proposals'] for z in a])
d=np.linalg.norm(q[:,1,:,:2]-xy[:,None],axis=-1)<=10
def predict(x,mode):
    v=x[...,2:]
    mix=np.sqrt(v*v[...,:1])
    rank=(v if mode=='feature' else mix).argmax(-2)
    if mode=='keepRank':rank*=0
    score={'feature':v.max(-2),'keepRank':mix[...,0,:],'keepScore':v[...,0,:1]+np.zeros_like(rank),'both':mix.max(-2)}[mode]
    return rank,score
res={}
for mode in ('feature','keepRank','keepScore','both'):
    _,cl=predict(pc,mode)
    rank,s=predict(q,mode)
    loc=d[np.arange(512)[:,None],rank[:,1]]
    sub={}
    for kind,cut in [('locked',np.sort(cl,0)[-19]),('equal',np.sort(s[:,0],0)[-26])]:
        hit=loc&(s[:,1]>cut)
        fp=(s[:,0]>cut)
        sub[kind]=dict(hit=hit.sum(0).tolist(),fp=fp.sum(0).tolist(),loc=loc.sum(0).tolist())
        if mode=='both':
            assert sub[kind]['hit']==[r[kind]['confirm'][n]['hit'] for n in pr['channels']]
        print(mode,kind,hit.sum(0),fp.sum(0))
    res[mode]=sub
# At a fixed false alarm count, separate detection from localization.
# Also compare matched pair positive-vs-negative preference (not independent population AUC).
z=np.array([v['peaks'] for v in a])
v=z[:,:,:,:,0]
pref=(v[:,1]>v[:,0]).mean(0)
res['preference']=pref.tolist()
print('preference',np.round(pref,3))
# find any oracle complementarity across the five candidates. Not a deployable rule.
base=d[:,0]
res['missedByFirst']=int(sum(~base&d.any(1)))
res['familyCeiling']=d.any(1).reshape(-1,4,2).sum((0,2)).tolist()
res['familyFirst']=base.reshape(-1,4,2).sum((0,2)).tolist()
print('family',res['familyFirst'],res['familyCeiling'])
if '--archive' in sys.argv:
    with (p/'diagnostic.json').open('x',encoding='utf8') as f:json.dump(res,f,indent=1,allow_nan=False)
