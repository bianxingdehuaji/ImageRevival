"""Numerical audit of D7/8. No images or GPU."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
src=Path(__file__).resolve()
root=src.parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p=root/'contexthold01'
q=root/'contextk01'
def load(f):
    return json.loads(f.read_text())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def put(f,a):
    if f.exists():
        assert load(f)==a
    elif '--archive' in sys.argv:
        with f.open('x') as h:
            json.dump(a,h,allow_nan=False)
def ci(x):
    k,n=x.sum(),len(x)
    t=1.96**2
    return [(k+t/2+j*1.96*np.sqrt(k*(1-k/n)+t/4))/(n+t) for j in [-1,1]]
lock=load(p/'lock.json')
cuts=np.array(lock['cuts'])
assert lock['cal']==sha(p/'cal.json')
assert np.allclose(np.sort(np.array(load(p/'cal.json'))[:,:,0],0)[-51],cuts)
assert load(p/'protocol.json')['code']==sha(src.with_name('ie_hold.py'))
assert load(p/'protocol.json')['plan']==sha(src.parents[2]/'report/2027-01-01_IE_D78.md')
def readparts(folder,letter):
    end=load(folder/'complete.json')
    out=[]
    for b,h in enumerate(end['files']):
        f=folder/f'{letter}{b}.json'
        assert sha(f)==h
        out+=load(f)
    return out
def score(rows,v,n):
    xy=np.array([r[3] for r in rows])
    assert v.shape==(len(rows),3,3,3) and np.isfinite(v).all()
    fp=v[:,0,:,0]>cuts
    near=np.linalg.norm(v[:,1:,:,1:]-xy[:,None,None,:],axis=-1)<=10
    hit=(v[:,1:,:,0]>cuts)&near
    i=np.array([r[2] for r in rows])
    assert np.array_equal(i,np.tile(np.arange(n),len(i)//n))
    rates=fp.reshape(-1,n,3).mean(1)
    summary=dict(n=len(rows),fp=fp.sum(0).tolist(),worst=rates.max(0).tolist(),fail=(rates>.15).sum(0).tolist(),
        hit=hit.sum(0).tolist(),near=near.sum(0).tolist(),strong=hit[i%2==1].sum(0).tolist(),
        byfamily=[hit[(i//2)%4==j,1].sum(0).tolist() for j in range(4)],
        oldfamily=[hit[i%3==j,0].sum(0).tolist() for j in range(3)],
        intervals=[ci(hit[:,1,j]) for j in range(3)],grid=hit.reshape(-1,n,2,3).sum(1).tolist())
    print({k:v for k,v in summary.items() if k not in ['intervals','grid','oldfamily']})
    return summary,hit
def contrast(diff,n):
    rng=np.random.default_rng(77050)
    boot=np.mean([rng.choice(t,(5000,n)).mean(1) for t in diff.reshape(-1,n)],0)
    return [int(sum(diff>0)),int(sum(diff<0)),float(diff.mean()),*np.quantile(boot,[.025,.975]).tolist()]
rows=readparts(p,'test')
assert len(set(r[5] for r in rows))==len(rows)==3072
stats,hit=score(rows,np.array([r[-1] for r in rows]),192)
stats['distance']=np.median(np.array([r[4] for r in rows]).reshape(-1,4,2,2),axis=(0,2)).tolist()
stats['paired']=[contrast(hit[:,1,j].astype(int)-hit[:,0,j],192) for j in range(3)]
stats['methods']=[contrast(hit[:,1,2].astype(int)-hit[:,1,j],192) for j in range(2)]
print('paired',stats['paired'],stats['methods'],stats['distance'])
put(p/'summary.json',stats)
if not (q/'complete.json').exists():
    sys.exit()
assert load(q/'protocol.json')['code']==sha(src.with_name('ie_hold_k.py'))
assert load(q/'protocol.json')['parent']==sha(p/'lock.json')
rr=readparts(q,'k')
ref=[r for r in rows if r[2]<48]
assert len(rr)==len(ref)==768
for a,b in zip(rr,ref):
    assert a[:4]==b[:4] and a[4]==b[5]
v=np.array([r[-1] for r in rr])
assert np.allclose(v[:,:,0],np.array([r[-1] for r in ref]),atol=.0001)
err=np.array([r[5] for r in rr])
res=dict(err=np.quantile(err,[.5,.95,1]).tolist())
print('err',res['err'])
for j in range(4):
    r,z=score(rr,v[:,:,j],48)
    if not j:
        first=z.astype(int)
    r['paired']=[[contrast(z[:,t,k].astype(int)-first[:,t,k],48) for k in range(3)] for t in range(2)]
    res[str(j)]=r
assert sha(q/'stress.json')==load(q/'complete.json')['stress']
stress=load(q/'stress.json')
res['stress']=score(stress,np.array([r[-1] for r in stress]),192)[0]
high=[r for r in rows if r[1]==3]
res['reference']=score(high,np.array([r[-1] for r in high]),192)[0]
put(q/'summary.json',res)
