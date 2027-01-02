"""Post hoc: repeat threshold calibration using resampled negative scenes and test sets."""
from pathlib import Path
import numpy as np,json,sys
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(d,n):
    return json.loads((d/n).read_text())
q=read(p,'protocol.json')
parent=p.parent/q['parent'] if 'parent' in q else p
small=q['stream']==76501
names=read(parent,'protocol.json')['names']
def data(f):
    rows=read(parent,f)
    corrected=read(p,f)
    for r,t in zip(rows,corrected,strict=True):
        assert r['sha']==t['sha']
        for k in ('neg','pos'):
            if t[k] is not None:
                r[k][:3]=t[k]
    return rows
cal=data('cal.json')
test=[r for b in range(4) for r in data(f'test{b}.json') if r['c']<4]
for rows in [cal,test]:
    assert len(set((r['b'],r['c'],r['i']) for r in rows))==len(rows)
    assert [(r['b'],r['c'],r['i']) for r in rows]==sorted((r['b'],r['c'],r['i']) for r in rows)
null=np.array([r['neg'] for r in cal])[:,:,0]
neg=np.array([r['neg'] for r in test])[:,:,0]
pos=np.array([r['pos'] for r in test])
xy=np.array([r['xy'] for r in test])
d=np.linalg.norm(pos[:,:,1:]-xy[:,None,:],axis=2)
close=d<=10
det=pos[:,:,0]
cut=np.array(read(p,'lock.json')['cuts']+read(parent,'lock.json')['cuts'][3:])
k=int(q.get('alpha',.1)*(len(cal)+1))
assert np.all(np.sort(null,axis=0)[-k]==cut)
rng=np.random.default_rng(76618)
def strat(n,g):
    return (rng.integers(n//g,size=(50,g,n//g))+np.arange(g)[None,:,None]*(n//g)).reshape(50,n)
fp=[]
hit=[]
for _ in range(60):
    threshold=np.partition(null[strat(len(cal),8)],-k,axis=1)[:, -k,None,:]
    j=strat(len(test),16)
    fp.append((neg[j]>threshold).mean(1))
    hit.append(((det[j]>threshold)&close[j]).mean(1))
fp=np.concatenate(fp)
hit=np.concatenate(hit)
summary={}
for i,name in enumerate(names):
    info=dict(fp=int(sum(neg[:,i]>cut[i])),hit=int(sum((det[:,i]>cut[i])&close[:,i])),
        hit95=np.quantile(hit[:,i],[.025,.975]).tolist(),fp95=np.quantile(fp[:,i],[.025,.975]).tolist(),
        delta98=np.quantile(hit[:,i]-hit[:,2],[.00625,.99375]).tolist(),
        family_fp=[int(sum((neg[:,i]>cut[i]).reshape(4,-1)[b])) for b in range(4)])
    summary[name]=info
    if name.endswith('bank') or not small:
        print(name,info['fp'],info['hit'],np.round(info['hit95'],4),np.round(info['delta98'],4),info['family_fp'])
for n in (['Two','Aniso'] if small else []):
    for k0 in ['out9','front9']:
        i,j=names.index(n+'_rg5_bank'),names.index(n+'_'+k0+'_bank')
        key=n+'_rg5-'+k0
        summary[key]=np.quantile(hit[:,i]-hit[:,j],[.00625,.99375]).tolist()
        print(key,summary[key])
f=p/'threshold_uncertainty.json'
if f.exists():
    assert read(p,f.name)==summary
elif '--archive' in sys.argv:
    with f.open('x') as h:
        json.dump(summary,h,allow_nan=False)
