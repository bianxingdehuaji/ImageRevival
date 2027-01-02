"""Scene-block empirical AUC, paired resampling and two-order decomposition."""
from pathlib import Path
import numpy as np,sys,json,hashlib,sqlite3
from scipy.stats import rankdata
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text())
pr=read('protocol')
assert pr['code']==hashlib.sha256(Path(__file__).with_name('ie_f.py').read_bytes()).hexdigest()
assert pr['plan']==hashlib.sha256((PROJECT_ROOT/'report/2027-01-01_IE_F_plan.md').read_bytes()).hexdigest()
assert (p/'cuts.json').stat().st_mtime_ns<(p/'1_0.json').stat().st_mtime_ns
db=sqlite3.connect((p/'eval.db').resolve().as_uri()+'?mode=ro',uri=True)
assert dict(db.execute('select run_id,count(*) from sim_metrics group by run_id'))=={v:4096 if k=='173' else 512 for k,v in read('complete')['ids'].items()}
db.close()
def fields(t,n):
    r=[v for i in range(0,n,8) for v in read(f'{t}_{i}')]
    assert [z['i'] for z in r]==list(range(6000+t*1000,6000+t*1000+n))
    return r
c=fields(0,512);r=fields(1,256)
assert len(set(v['sha'] for v in c+r))==768
cal=np.array([v['runs']['173'] for v in c])
cut=np.sort(cal,0)[-25]
assert np.array_equal(cut,read('cuts'))
def stack(rid,n,k):return np.array([v['runs'][str(rid)] for v in r[:n]]).reshape(n,k,2,2,8)
z=stack(173,256,3)
def auc(x):
    a=x.reshape(-1,2,2,8)
    return (rankdata(np.concatenate([a[:,0],a[:,1]]),axis=0)[len(a):].mean(0)-(len(a)+1)/2)/len(a)
def kernel(x,m,i,j):
    a=x[:,:,1,i,m];b=x[:,:,0,j,m]
    d=a[:,None,:,None]-b[None,:,None,:]
    return ((d>0)+.5*(d==0)).mean((2,3))
rng=np.random.default_rng(77986)
def sample(n):return np.stack([rng.choice(np.where(np.arange(n)//2%4==i)[0],(10000,n//4)) for i in range(4)],1).reshape(10000,n)
idx=sample(256);ic=sample(512)
W=np.zeros((10000,256))
np.add.at(W,(np.arange(10000)[:,None],idx),1/256)
def boot(k):return ((W@k)*W).sum(1)
def ci(x):return np.quantile(x,[.025,.975],axis=0).tolist()
out=dict(err=max(v['err'] for v in c+r),auc=auc(z).tolist(),reps=[auc(z[:,i]).tolist() for i in range(3)],
         seeds={rid:auc(stack(rid,128,3 if rid==173 else 1)[:,0]).tolist() for rid in (173,195,197)},
         families=[auc(z[np.arange(256)//2%4==i]).tolist() for i in range(4)],stages={})
prev=None
for m,name in enumerate(pr['names']):
    nn,ff,nf,fn=[kernel(z,m,i,j) for i,j in [(0,0),(1,1),(0,1),(1,0)]]
    np.testing.assert_allclose([nn.mean(),ff.mean()],auc(z)[:,m],atol=1e-12)
    diff=nn-ff
    positive=(nn-fn+nf-ff)/2
    negative=diff-positive
    a=boot(diff);b=boot(positive)
    s=dict(diff=float(diff.mean()),ci=ci(a),positive=float(positive.mean()),negative=float(negative.mean()),posCI=ci(b),negCI=ci(a-b),
           cross=[float(nf.mean()),float(fn.mean())],excludeSame=float((diff.sum()-diff.trace())/(256*255)))
    if prev is not None:s.update(step=float(diff.mean()-prev[0]),stepCI=ci(a-prev[1]))
    if m==2:front=(diff.mean(),a)
    if m>=3:s.update(front=float(diff.mean()-front[0]),frontCI=ci(a-front[1]))
    prev=(diff.mean(),a)
    out['stages'][name]=s
    print(name,np.round([*auc(z)[:,m],s['diff'],*s['ci'],s['positive'],s['negative']],4),flush=True)
def rates(v,t):return (v>t).mean((1,2))
x=z[...,7]
def threshold(t):
    return (x>t).mean((0,1))
out['threshold']=dict(cut=cut[:,7].tolist(),locked=threshold(cut[:,7]).tolist(),equal=threshold(np.sort(x[:,:,0].reshape(-1,2),0)[-39]).tolist())
v=[]
for i in range(0,10000,100):
    t=np.partition(cal[ic[i:i+100],:,7],-25,axis=1)[:,-25]
    rate=rates(x[idx[i:i+100]],t[:,None,None,None,:])
    v.extend(rate[:,:,0]-rate[:,:,1])
out['threshold']['ci']=ci(v)
out['quantiles']=np.quantile(x,[.05,.5,.95],axis=(0,1)).tolist()
out['paired']=(x[:,:,1]>x[:,:,0]).mean((0,1)).tolist()
print(out['threshold'],out['paired'])
if '--archive' in sys.argv:
    with (p/'summary.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=1,allow_nan=False)
