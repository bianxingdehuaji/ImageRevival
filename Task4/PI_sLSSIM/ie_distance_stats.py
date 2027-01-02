"""CPU only readout, no fitting or candidate selection."""
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import json,hashlib,sys,sqlite3
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(k):return json.loads((p/(k+'.json')).read_text(encoding='utf8'))
pr=read('protocol')
assert sha(Path(__file__).with_name('ie_distance.py'))==pr['code']
assert sha(PROJECT_ROOT/'report/2027-01-01_IE_distance_plan.md')==pr['plan']
for tag in ['seal','outcomes']:
    seal=read(tag)
    assert len(seal)==32 and all(sha(p/key)==val for key,val in seal.items())
assert (p/'seal.json').stat().st_mtime_ns<(p/'truth0.json').stat().st_mtime_ns
pred=[read('pred'+str(i)) for i in range(32)]
obs=[read('truth'+str(i)) for i in range(32)]
for i in range(32):
    for b in range(4):
        r,s=pred[i][b],obs[i][b]
        assert r['xy']==s['xy']==obs[i][0]['xy'] and r['conditions']==s['conditions']
        assert s['err']<1e-10 and r['bg']==s['bg']==b and r['i']==s['i']==i
        assert len(s['conditions'])==(13 if i<16 and b<2 else 3)
db=sqlite3.connect((p/'eval.db').resolve().as_uri()+'?mode=ro',uri=True)
counts=dict(db.execute('select run_id,count(*) from sim_metrics group by run_id'))
assert all(counts[j]==(1408 if k in ['138','173'] else 192) for k,j in read('complete')['ids'].items())
db.close()
rng=np.random.default_rng(77800)
def indices(n):
    return np.stack([rng.choice(np.where(np.arange(n)//2%4==i)[0],(10000,n//4)) for i in range(4)],axis=1).reshape(-1,n)
idx={n:indices(n) for n in [16,32]}
def avg(x):
    return x.mean(0).tolist()
def summ(x):
    b=x[idx[len(x)]].mean(1)
    return dict(value=avg(x),ci=np.quantile(b,[.0125,.9875],axis=0).tolist(),negative=(x<0).sum(0).tolist(),
        families=[avg(x[np.arange(len(x))//2%4==j]) for j in range(4)])
def matrix(z,fn,n=32,m=4):
    return np.array([[fn(v) for v in q[:m]] for q in z[:n]])
def corr(x,y):
    def rank(z):
        a=rankdata(z,axis=-1)
        a-=a.mean(-1,keepdims=True)
        return a/np.linalg.norm(a,axis=-1,keepdims=True)
    return (rank(x)*rank(y)).sum(-1)
def correlation(x,y):
    j=idx[len(x)]
    b=corr(x[j].transpose(0,2,1),y[j][:,None,:])
    assert np.isfinite(b).all()
    return dict(r=corr(x.T,y).tolist(),ci=np.quantile(b,[.00625,.99375],axis=0).tolist(),diff=np.quantile(b[:,:1]-b[:,1:],[.025,.975],axis=0).tolist())
out=dict(std=avg(matrix(pred,lambda r:r['std'])),density=avg(matrix(pred,lambda r:r['density'])),
         error=max(v['err'] for z in obs for v in z),bh=avg(matrix(obs,lambda r:r['bh'][:3])),
         overlap=avg(matrix(obs,lambda r:r['overlap'],16,1))[0],conditions=obs[0][0]['conditions'])
print('controls',out)
for name,ids in pr['ids'].items():
    def get(rid,n=32,m=4,allstates=False):
        return matrix(obs,lambda v:v['runs'][str(rid)]['gain'][:None if allstates else 3],n,m)
    g=get(ids[0]);d=g[:,:,1]-g[:,:,2]
    a=dict(means=avg(g),nearFar=summ(d),clusterDiff=summ(d[:,:1]-d[:,1:]),relative=avg(d)/np.array(avg(g[:,:,2])))
    a['relative']=a['relative'].tolist()
    seeds=np.stack([get(r,16,2) for r in ids],-1)
    sd=seeds[:,:,1]-seeds[:,:,2]
    a['seedDiff']=summ(sd[:,0]-sd[:,1])
    a['seedMean']=summ((sd[:,0]-sd[:,1]).mean(1))
    curve=get(ids[0],16,2,True)
    a['curve']=avg(curve)
    a['closeFar']=summ(curve[:,:,[3,1,4]].mean(2)-curve[:,:,[7,8,2]].mean(2))
    dose=curve[:,:,[9,1,11]]-curve[:,:,[10,2,12]]
    a['dose']=avg(dose)
    a['strongWeak']=summ(dose[:,:,2]-dose[:,:,0])
    a['orderedDose']=(np.diff(dose,axis=2)<0).all(2).sum(0).tolist()
    def features(r):
        u=r['runs'][str(ids[0])]
        return [v[1]-v[2] for v in (u['flip'],r['wf'],u['inp'])]+[r['local']]
    features=matrix(pred,features)
    a['predict']=[correlation(features[:,j],-d[:,j]) for j in range(4)]
    print(name,'means',np.round(g.mean(0),5),'diff',np.round(avg(d),5),'contrast',a['clusterDiff'],'seeds',a['seedMean'])
    print('curve',np.round(a['curve'],4),'close',a['closeFar'],'dose',a['dose'],a['strongWeak'])
    print('prediction',a['predict'][:2])
    out[name]=a
if '--archive' in sys.argv:
    with (p/'summary.json').open('x',encoding='utf8') as f:json.dump(out,f,allow_nan=False,indent=1)
