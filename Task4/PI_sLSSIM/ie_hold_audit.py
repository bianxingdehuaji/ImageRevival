"""Read-only numerical comparison, with optional CPU observer cross-check on replayed draws."""
import json,sys,hashlib
import numpy as np
from pathlib import Path
src=Path(__file__).resolve()
root=src.parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p=root/'contexthold01'
q=root/'contextholdmatch01'
def read(f):
    return json.loads(f.read_text())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def store(f,obj):
    if f.exists():
        assert read(f)==obj
    elif '--archive' in sys.argv:
        with f.open('x') as h:
            json.dump(obj,h,allow_nan=False)
if '--cpu' in sys.argv:
    import ie_hold as h
    from ie_search_check import cpu
    h.init()
    errors=[]
    for b in range(4):
        r=read(p/f'test{b}.json')
        for c in range(4):
            z,*_=h.block(b,c,0)
            j=b+c
            ref=r[c*192+j]
            assert h.fingerprint(z[j::8])==ref[5]
            for a in range(3):
                out=cpu(z[j+8*a].cpu().numpy())
                errors.append(np.abs(out-np.array(ref[6][a][:2])).max(0))
    diff=np.max(errors,axis=0)
    print('CPU',len(errors),diff)
    assert diff[0]<.001 and diff[1:].max()==0
    store(p/'cpu.json',dict(n=len(errors),maxdiff=diff.tolist()))
    sys.exit()
def compare(rows,peaks,negative,cuts,n,k):
    xy=np.array([r[3] for r in rows])
    near=np.hypot(peaks[...,1]-xy[:,0,None,None],peaks[...,2]-xy[:,1,None,None])<=10
    post=np.sort(negative.reshape(-1,n,3),axis=1)[:,-k-1,:].repeat(n,axis=0)
    assert np.all((negative>post).sum(0)==len(rows)//n*k)
    out=[]
    for th in (cuts[None,None,:],post[:,None,:]):
        hit=((peaks[...,0]>th)&near).astype(int)
        dif=hit[:,:,1]-hit[:,:,0]
        change=dif[:,1]-dif[:,0]
        rng=np.random.default_rng(77102)
        boot=np.mean([rng.choice(x,(5000,n)).mean(1) for x in change.reshape(16,n)],0)
        out.append(dict(counts=hit.sum(0).tolist(),I=float(change.mean()),ci=np.quantile(boot,[.025,.975]).tolist(),
             per_family=[hit[np.array([r[2]//2%4==j for r in rows])].sum(0).tolist() for j in range(4)]))
        print(out[-1])
    return out
rr=[x for b in range(4) for x in read(p/f'test{b}.json')]
v=np.array([x[6] for x in rr])
cuts=np.array(read(p/'lock.json')['cuts'])
a=compare(rr,v[:,1:],v[:,0,:,0],cuts,192,9)
if not (q/'complete.json').exists():
    sys.exit()
pr=read(q/'protocol.json')
assert pr['lock']==sha(p/'lock.json') and pr['code']==sha(src.with_name('ie_hold_equal.py'))
assert pr['plan']==sha(src.parents[2]/'report/2027-01-01_IE_D9_control.md')
eq=[]
for b,d in enumerate(read(q/'complete.json')['files']):
    f=q/f'equal{b}.json'
    assert sha(f)==d
    eq.extend(read(f))
for x,y in zip(rr,eq,strict=True):
    assert x[:4]==y[:4] and np.isclose(min(x[4]),y[4]) and y[7]<1e-5
    assert min(y[5])>0 and max(y[5])<=1
b=compare(rr,np.array([r[6] for r in eq]),v[:,0,:,0],cuts,192,9)
store(q/'summary.json',dict(original=a,equal=b))

