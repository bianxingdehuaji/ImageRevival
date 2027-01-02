"""Cross-check physical spectrum pairs, input interventions and same-scene D9 results."""
from pathlib import Path
import hashlib,json,sqlite3,sys
import numpy as np
src=Path(__file__).resolve()
base=src.parents[2]
root=base/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p=root/'contextinternal01'
q=root/'contextspec03'
f=root/'contextfreq01'
def read(path):
    return json.loads(path.read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def put(path,value):
    if path.exists():
        assert read(path)==value
    elif '--archive' in sys.argv:
        with path.open('x') as h:
            json.dump(value,h,allow_nan=False)
pr=read(p/'protocol.json')
def check(d,tag):
    z=read(d/'protocol.json')
    assert z['weights']==pr['weights'] and z['ids']==pr['ids'] and z['layers']==pr['layers']
    assert z['code']==sha(src.with_name('ie_internal_'+tag+'.py'))
    assert z['plan']==sha(base/f'report/2027-01-01_IE_internal_{tag}.md')
    print(d.name,read(d/'complete.json'))
    return [r for b in range(4) for r in read(d/f'b{b}.json')]
def get(rows,ids,name):
    a=np.array([[r['runs'][str(i)][name] for i in ids] for r in rows])
    assert np.isfinite(a).all()
    return a
def summarise(x):
    z=x.mean(1)
    return dict(mean=float(z.mean()),seed=x.mean(0).tolist(),median=float(np.median(z)),
          limits=np.quantile(z[idx].mean(1),[.025,.975]).tolist(),positive=int(sum(z>0)),
          bg=z.reshape(4,-1).mean(1).tolist())
def sample(n):
    rng=np.random.default_rng(77213)
    return (rng.integers(n,size=(5000,4,n))+np.arange(4)[None,:,None]*n).reshape(5000,-1)
if (f/'complete.json').exists():
    fr=check(f,'frequency')
    result={}
    for col in [-1,3,4,5]:
        rr=[r for r in fr if r['col']==col]
        assert [(r['bg'],r['i']) for r in rr]==[(b,i) for b in range(4) for i in range(3)]
        ids=pr['ids'][rr[0]['name']]
        tr=get(rr,ids,'layers')
        g=get(rr,ids,'signed')
        assert np.max(abs(g[...,0]+g[...,1]-g[...,2]))<.001
        assert np.allclose(tr[:,:,:,0,0],3 if col<0 else 1,atol=1e-5)
        assert np.allclose(tr[:,:,:,11,0],abs(g[...,2]),atol=1e-5)
        z=tr[:,:,:,1:,0]/tr[:,:,:,0:1,0]
        cancel=abs(g[...,2])/g[...,5]
        result[str(col)]=dict(mean=g.mean((0,1)).tolist(),seed=g.mean(0).tolist(),stages=z.mean((0,1)).tolist(),
             cancellation=np.median(cancel,axis=(0,1)).tolist(),
             smaller=int(sum(abs(g[:,:,1,2]).mean(1)<abs(g[:,:,0,2]).mean(1))),
             magnitude=abs(g[...,2]).mean((0,1)).tolist(),absSeed=abs(g[...,2]).mean(0).tolist())
        print(col,'projected',np.round(z.mean((0,1)),4),'gains',np.round(g.mean((0,1)),4),
              'abs',result[str(col)]['magnitude'],'smaller',result[str(col)]['smaller'])
    put(f/'summary.json',result)
if not (q/'complete.json').exists():
    sys.exit()
spec=check(q,'spectrum')
assert [(r['bg'],r['i']) for r in spec]==[(b,i) for b in range(4) for i in range(1,24,2)]
assert max(r['error'] for r in spec)<1e-10 and len(set(r['sha'] for r in spec))==48
end=read(q/'complete.json')
with sqlite3.connect((q/'eval.db').as_uri()+'?mode=ro',uri=True) as db:
    got=db.execute('select run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse from sim_metrics').fetchall()
    expected=[(end['ids'][str(i)],key,*v) for r in spec for i,key,*v in r['metrics']]
    assert len(got)==len(set(got))==len(expected)==864 and set(got)==set(expected)
    for i,path in db.execute('select run_id,ckpt_path from sim_runs'):
        k=next(j for j in end['ids'] if end['ids'][j]==i)
        assert sha(base/path)==pr['weights'][k]
print('spec cosine',np.median([r['similarity'] for r in spec],0))
if not (p/'complete.json').exists():
    sys.exit()
rows=[r for b in range(4) for i in [0,8,16] for r in read(p/f'b{b}_{i}.json')]
strong=rows[1::2]
assert [(r['bg'],r['i']) for r in strong]==[(r['bg'],r['i']) for r in spec]
idx=sample(12)
summ={}
for name,ids in pr['ids'].items():
    a=get(strong,ids,'layer')[:,:,:2,:,0]
    b=get(spec,ids,'layer')[...,0]
    summ[name]=dict(before=a.mean((0,1)).tolist(),matched=b.mean((0,1)).tolist())
    print(name,'control',np.round(b.mean((0,1)),4))
    for key,i,j in [('input_head',0,1),('head_rg5',1,6),('rg5_post',6,12),('head_post',1,12),('relu_pre',10,11)]:
        def contrast(x):
            d=x[:,:,1]-x[:,:,0]
            return d[:,:,j]-d[:,:,i]
        u,v=contrast(a),contrast(b)
        summ[name][key]=[summarise(x) for x in [u,v,u-v]]
        print(key,[(round(r['mean'],4),np.round(r['limits'],4)) for r in summ[name][key]])
put(q/'summary.json',summ)
# connect the very same noisy exposure pairs to scores from external physical observer
pairs=[r for b in range(4) for r in read(root/'contextholdmatch01'/f'equal{b}.json')[576:600]]
cuts=np.array(read(root/'contexthold01/lock.json')['cuts'])
peaks=np.array([r[6] for r in pairs])
xy=np.array([r[3] for r in pairs])
ok=((np.linalg.norm(peaks[...,1:]-xy[:,None,None,:],axis=-1)<=10)&(peaks[...,0]>cuts)).astype(int)
pref=(ok[:,:,1]-ok[:,:,0])
change=pref[:,1]-pref[:,0]
print('D9',ok.sum(0),np.unique(change,return_counts=True))
link=dict(counts=ok.sum(0).tolist())
idx=sample(24)
for name,ids in pr['ids'].items():
    a=get(rows,ids,'probe')
    z=get(rows,ids,'layer')
    r={}
    for label,t in [('native',a[...,6]),('r5',a[...,3]),('split',a[...,3]-a[...,7]),('A5',z[...,6,2])]:
        for m,j in [('noisy',4),('clean',0)]:
            d=t[:,:,j+1]-t[:,:,j]
            u=d.mean(1)
            corr=np.corrcoef(change,u)[0,1]
            r[m+label]=dict(change=summarise(d),corr=float(corr),
                 conditional=[float(u[change<0].mean()),float(u[change==0].mean()),float(u[change>0].mean()) if (change>0).any() else None])
            print(name,m,label,round(u.mean(),5),round(corr,3))
    link[name]=r
put(p/'link.json',link)
