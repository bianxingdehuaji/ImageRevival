"""Check complete scene RCAN interaction decomposition; no inference."""
import sys,json,hashlib,sqlite3
import numpy as np
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text(encoding='utf8'))
pr=read('protocol')
for path,key in [(Path(__file__).with_name('ie_compete.py'),'code'),(PROJECT_ROOT/'report/2027-01-01_IE_compete_plan.md','plan')]:
    assert hashlib.sha256(path.read_bytes()).hexdigest()==pr[key]
db=sqlite3.connect((p/'eval.db').resolve().as_uri()+'?mode=ro',uri=True)
assert dict(db.execute('select run_id,count(*) from sim_metrics group by run_id'))=={k:384 for k in read('complete')['ids'].values()}
db.close()
r=[x for b in range(4) for i in range(0,16,4) for x in read(f'{b}_{i}')]
assert len(set(x['sha'] for x in r))==64 and [x['i'] for x in r]==list(range(16))*4
d=np.array([x['dist'] for x in r])
u=d[:,1]/d[:,2]
out=dict(err=max(x['err'] for x in r),dist=d.mean(0).tolist(),ratio=np.quantile(u,[0,.5,1]).tolist())
print(out)
ix=(np.arange(4)[None,:,None]*16+np.random.default_rng(77702).integers(16,size=(10000,4,16))).reshape(10000,64)
families=np.arange(64)//2%4
def summary(x):
    m=x.mean(1)
    return dict(mean=float(m.mean()),ci=np.quantile(m[ix].mean(1),[.00625,.99375]).tolist(),
        pos=int(sum(m>0)),neg=int(sum(m<0)),median=float(np.median(m)),seeds=x.mean(0).tolist(),
        bg=m.reshape(4,16).mean(1).tolist(),families=[float(m[families==i].mean()) for i in range(4)])
for n,ids in pr['ids'].items():
    x=np.array([[a['runs'][str(i)] for i in ids] for a in r])
    assert x.shape==(64,3,5,11) and np.isfinite(x).all()
    assert abs(x[:,:,3:,0]-x[:,:,:1,0]).max()<1e-4
    err=abs(x[:,:,:,5]-x[:,:,:1,5]-x[:,:,:,7]-x[:,:,:,8]).max()
    assert err<1e-4
    a=dict(avg=x.mean((0,1)).tolist(),err=float(err))
    print(n,'maxerr',err,'avg',np.round(np.array(a['avg'])[:,[0,2,5,6,7,8]],5))
    for label,i,j in [('Near',1,0),('Far',2,0),('physical',1,2),('additive',3,4)]:
        t=x[:,:,i]-x[:,:,j]
        a[label]={c:summary(t[:,:,l]) for l,c in enumerate(pr['cols'][:-1])}
        a[label]['absolute']=summary(abs(x[:,:,i,6])-abs(x[:,:,j,6]))
        z=a[label]['post']
        print(label,np.round([z['mean'],*z['ci'],z['neg'],*z['seeds'],*z['families']],6))
    a['frontPath']=summary(x[:,:,1,6]-x[:,:,2,6]-x[:,:,3,6]+x[:,:,4,6])
    a['notGate']=summary(x[:,:,1,7]-x[:,:,2,7])
    out[n]=a
if '--archive' in sys.argv:
    with (p/'summary.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=1,allow_nan=False)
