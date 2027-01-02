"""CPU review, no fitting. --archive exclusive create."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(name):
    return json.loads((p/(name+'.json')).read_text(encoding='utf8'))
pr=read('protocol')
assert hashlib.sha256(Path(__file__).with_name('ie_cancel.py').read_bytes()).hexdigest()==pr['code']
assert hashlib.sha256((PROJECT_ROOT/'report/2027-01-01_IE_cancel_plan.md').read_bytes()).hexdigest()==pr['plan']
def fields(t,n):
    return [r for b in range(4) for i in range(0,n,8) for r in read(f'{t}_{b}_{i}')]
cal=fields(0,64)
test=fields(1,96)
assert len({r['sha'] for r in cal+test})==640
cut=np.array(read('cuts'))
assert np.array_equal(np.sort(np.array([r['peaks'][0] for r in cal])[:,:,0],0)[-12],cut)
a=np.array([r['peaks'] for r in test])
assert a.shape==(384,2,9,3) and np.isfinite(a).all()
xy=np.array([r['xy'] for r in test])
loc=np.linalg.norm(a[:,1,:,1:]-xy[:,None],axis=-1)<=10
stats={}
for label,thr in [('locked',cut),('equal',np.sort(a[:,0,:,0],0)[-20])]:
    fp=a[:,0,:,0]>thr
    if label=='equal':assert (fp.sum(0)==19).all()
    hit=loc&(a[:,1,:,0]>thr)
    stats[label]={}
    for j,name in enumerate(pr['names']):
        win=int(sum(hit[:,j]&~hit[:,0]))
        lose=int(sum(~hit[:,j]&hit[:,0]))
        stats[label][name]=dict(fp=int(sum(fp[:,j])),hit=int(sum(hit[:,j])),win=win,lose=lose,
          loc=int(sum(loc[:,j])),bybg=hit[:,j].reshape(4,96).sum(1).tolist(),falsebg=fp[:,j].reshape(4,96).sum(1).tolist(),
          byfamily=hit[:,j].reshape(-1,4,2).sum((0,2)).tolist(),
          p=binomtest(win,win+lose).pvalue if win+lose else 1.)
        print(label,name,fp[:,j].sum(),hit[:,j].sum(),win,lose,round(stats[label][name]['p'],5),loc[:,j].sum())
def measure(x):
    # scene,seed,contrast,readout
    r=np.abs(x[...,1]).mean((0,1))/np.abs(x[...,0]).mean((0,1))
    signal=x[:,:,0,1:].mean((0,1))
    noise=np.sqrt((x[:,:,1:3,1:]**2).mean((0,1,2)))
    return np.r_[r[:3],r[0]-r[1],r[0]-r[2],signal,noise,signal/noise]
ix=(np.arange(4)[None,:,None]*16+np.random.default_rng(77302).integers(16,size=(5000,4,16))).reshape(5000,64)
for n,ids in pr['ids'].items():
    x=np.array([[r['terms'][str(i)] for i in ids] for r in test if r['terms']])
    assert x.shape==(64,3,4,5) and np.isfinite(x).all()
    assert np.max(abs(x[:,:,3,1:]-(x[:,:,0,1:]+x[:,:,2,1:]-x[:,:,1,1:])))<1e-4
    ci=np.quantile([measure(x[k]) for k in ix],[.025,.975],axis=0)
    stats[n]=dict(value=measure(x).tolist(),ci=ci.tolist(),seed=[measure(x[:,i:i+1]).tolist() for i in range(3)],
        family=[measure(x[np.arange(64)//2%4==i]).tolist() for i in range(4)])
    print(n,np.round(measure(x),4),np.round(ci[:,:5],4))
assert len(read('complete')['ids'])==6
if '--archive' in sys.argv:
    with (p/'summary.json').open('x',encoding='utf8') as out:json.dump(stats,out,allow_nan=False,indent=1)
