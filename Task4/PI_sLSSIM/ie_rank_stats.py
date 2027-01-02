"""All paired ranks, no winner selection. CPU only."""
from pathlib import Path
import numpy as np
import sys,json,hashlib,itertools,sqlite3
from scipy.stats import binomtest
PROJECT_ROOT=Path(__file__).resolve().parents[2]
root=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p=root/sys.argv[1]
def read(name):return json.loads((p/(name+'.json')).read_text(encoding='utf8'))
def check(path,key):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==pr[key]
pr=read('protocol')
check(Path(__file__).with_name('ie_rank.py'),'script')
check(PROJECT_ROOT/'report/2027-01-01_IE_rank_plan.md','plan')
names=pr['names']
cid=read('complete')['ids']
db=sqlite3.connect((p/'eval.db').resolve().as_uri()+'?mode=ro',uri=True)
rows={(i,k):[ps,ss,nrmse,rse] for i,k,ps,ss,nrmse,rse in db.execute('SELECT run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics')}
db.close()
def data(b):
    v=[]
    for g,k in itertools.product(range(4),repeat=2):
        for j,r in enumerate(read(f'{b}_{g}_{k}')):
            assert r['i']==8000+1000*k+16*b+j
            assert np.isfinite(r['score']).all() and np.isfinite(r['quality']).all()
            for t,qual in enumerate(r['quality']):
                for n,y in zip(names[:6],qual):
                    assert rows[cid[n],f"{g}_{r['i']}_{t}"]==[y[0],y[1],y[5],y[6]]
            v.append(r)
    assert len(v)==256
    return v
neg=data(0)
test=data(1)+data(2)
assert len(set(r['sha'] for r in neg+test))==768
assert len(rows)==(256+512*2+64*3)*6
xy=np.array([r['xy'] for r in test])
cal=np.array([r['score'][0] for r in neg])[...,0]
a=np.array([r['score'][:2] for r in test])
cuts=np.sort(cal,axis=0)[-12]
assert np.array_equal(cuts,read('cuts'))
q=np.array([r['quality'][1] for r in test])[:,:,:5]
negval=a[:,0,...,0]
posval=a[:,1,...,0]
d=np.linalg.norm(a[:,1,...,1:3]-xy[:,None,None,None,:],axis=-1)
loc=d<=10
g=np.arange(512)//64%4
k=np.arange(512)//16%4
blocks={'batch':np.arange(512)//256,'bg':g,'condition':k,'family':np.arange(512)//2%4,'amp':np.arange(512)%2}
def group(x):return {key:[x[val==i].sum(0).tolist() for i in np.unique(val)] for key,val in blocks.items()}
def mc(x,y):
    a=int(sum(x&~y));b=int(sum(y&~x))
    return [a,b,float(binomtest(a,a+b).pvalue) if a+b else 1.]
out={'quality':q.mean(0).tolist(),'qualityByCondition':[q[k==i].mean(0).tolist() for i in range(4)]}
for n,v in zip(names,q.mean(0)):print(n,np.round(v,4))
for mode,c in [('locked',cuts),('equal',np.sort(negval,axis=0)[-26])]:
    hit=(posval>c)&loc
    fp=negval>c
    if mode=='equal':assert (fp.sum(0)==25).all()
    out[mode]=dict(hit=hit.sum(0).tolist(),fp=fp.sum(0).tolist(),loc=loc.sum(0).tolist(),correct=group(hit),false=group(fp))
    print(mode,'hit',hit.sum(0),'fp',fp.sum(0))
    if mode=='locked':primary=hit[:,0,0];false=fp[:,0,0]
    else:equal=hit[:,0,0]
rng=np.random.default_rng(77502)
def sample(num):
    return (np.arange(num)[None,:,None]*16+rng.integers(16,size=(50,num,16))).reshape(50,-1)
boot=[]
for _ in range(120):
    ic=sample(16);it=sample(32)
    c=np.partition(cal[ic,0,0],-12,axis=1)[:,[-12]]
    h=((posval[it,0,0]>c)&loc[it,0,0]).mean(1)
    f=(negval[it,0,0]>c).mean(1)
    boot.append(np.concatenate([q[it].mean(1),h[:,:6,None],f[:,:6,None]],axis=2))
boot=np.concatenate(boot)
def vals(x,y):
    return np.r_[q[:,x].mean(0)-q[:,y].mean(0),primary[:,x].mean()-primary[:,y].mean(),false[:,x].mean()-false[:,y].mean()]
pairs={}
for y,x in itertools.combinations(range(6),2):
    key=names[x]+'-'+names[y]
    main=y==0 and x in (2,5)
    alpha=.00625 if main else .025
    ci=np.quantile(boot[:,x]-boot[:,y],[alpha,1-alpha],axis=0)
    z=vals(x,y)
    pairs[key]=dict(estimate=z.tolist(),bounds=ci.tolist(),alpha=alpha,mc=mc(primary[:,x],primary[:,y]),
      equal=mc(equal[:,x],equal[:,y]),batch=[[float((q[b,x,0]-q[b,y,0]).mean()),int(primary[b,x].sum()-primary[b,y].sum())] for b in [slice(0,256),slice(256,None)]])
    if main:print(key,np.round(z,4),np.round(ci,4),pairs[key]['batch'])
out['pairs']=pairs
if '--archive' in sys.argv:
    with (p/'summary.json').open('x',encoding='utf8') as f:json.dump(out,f,allow_nan=False,indent=1)
