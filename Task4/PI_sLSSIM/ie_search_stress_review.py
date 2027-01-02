"""Score the paired morphology checks, no CUDA."""
from pathlib import Path
import numpy as np,sys,json,hashlib
base=Path(__file__).resolve().parents[2]
root=base/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
def read(p,n):
    return json.loads((p/n).read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
ref=root/'contextorigin01'
p=root/'contextmismatch01'
q=root/'contextequal01'
def verify(d,script,plan):
    pr=read(d,'protocol.json')
    assert sha(Path(__file__).with_name('ie_search_'+script+'.py'))==pr['code']
    assert sha(base/f'report/2026-12-31_IE_D56_{plan}.md')==pr['plan']
    assert sha(ref/'lock.json')==pr['lock']
cuts=np.array(read(ref,'lock.json')['cuts'])
verify(p,'mismatch','mismatch')
rr=read(p,'scores.json')
assert len(rr)==2016
src={(b,r['c'],r['i']):r for b in range(4) for r in read(ref,f'test{b}.json')}
for b,c,i,d0,d1,xy,neg,pos,y in rr:
    a=src[b,c,i]
    assert (xy,neg,pos)==(a['xy'],a['neg'],a['pos'])
    if i%3==2:
        assert abs(d0-d1)<1e-10
def summary(peaks,xy):
    ok=(peaks[:,:,:,0]>cuts)&(np.linalg.norm(peaks[:,:,:,1:]-xy[:,None,None,:],axis=-1)<=10)
    gain=ok[:,:,2].astype(int)-ok[:,:,1]
    delta=gain[:,1]-gain[:,0]
    rng=np.random.default_rng(76880)
    by=delta.reshape(16,-1)
    bs=np.mean([rng.choice(x,(5000,len(x))).mean(1) for x in by],axis=0)
    return dict(hit=ok.sum(0).tolist(),gain=gain.mean(0).tolist(),delta=float(delta.mean()),
                ci=np.quantile(bs,[.025,.975]).tolist())
def put(folder,obj):
    print(folder.name,obj)
    f=folder/'summary.json'
    if f.exists():
        assert read(folder,f.name)==obj
    elif '--archive' in sys.argv:
        with f.open('x') as h:
            json.dump(obj,h,allow_nan=False)
results={}
for f in range(3):
    rows=[r for r in rr if r[2]%3==f]
    xy=np.array([x[5] for x in rows])
    a=summary(np.array([x[7:] for x in rows]),xy)
    a['distance']=np.median([x[3:5] for x in rows],axis=0).tolist()
    results[str(f)]=a
put(p,results)
if (q/'scores.json').exists():
    verify(q,'equal','equal')
    assert sha(p/'scores.json')==read(q,'protocol.json')['parent']
    rows=read(q,'scores.json')
    asserts=[r for r in rr if r[2]%3==1]
    for x,y in zip(rows,asserts,strict=True):
        assert x[:3]==y[:3] and x[5]==y[5] and np.isclose(x[3],min(y[3:5]))
        assert 0<min(x[4])<=max(x[4])<=1
    a=summary(np.array([x[6] for x in rows]),np.array([x[5] for x in rows]))
    a['distance']=float(np.median([x[3] for x in rows]))
    put(q,a)
