"""Paired E-series review. CPU, no simulation. No writes unless --archive."""
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr,binomtest
import sys,sqlite3,hashlib,json
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text(encoding='utf8'))
pr=read('protocol')
factor='conditions' in pr
src='ie_e_factor.py' if factor else 'ie_e_noise.py'
assert hashlib.sha256(Path(__file__).with_name(src).read_bytes()).hexdigest()==pr['code']
assert hashlib.sha256((PROJECT_ROOT/'report/2027-01-01_IE_E_plan.md').read_bytes()).hexdigest()==pr['plan']
db=sqlite3.connect((p/'eval.db').resolve().as_uri()+'?mode=ro',uri=True)
assert dict(db.execute('select run_id,count(*) from sim_metrics group by run_id'))=={v:(960 if factor else 2304) for v in read('complete')['ids'].values()}
db.close()
rng=np.random.default_rng(77900)
def sample(n,r):
    return np.stack([rng.choice(np.flatnonzero(np.arange(n)//2%4==b),(r,n//4)) for b in range(4)],axis=1).reshape(r,n)
def desc(x,alpha=.025):
    bs=np.concatenate([x[sample(len(x),100)].mean(1) for _ in range(100)])
    return dict(mean=x.mean(0).tolist(),interval=np.quantile(bs,[alpha,1-alpha],axis=0).tolist(),
                neg=(x<0).sum(0).tolist(),families=[x[np.arange(len(x))//2%4==i].mean(0).tolist() for i in range(4)])
out={}
if factor:
    rows=[read(f'b{i}') for i in range(16)]
    assert len({z['sha'] for r in rows for z in r})==48
    out['maxerr']=max(z['err'] for r in rows for z in r)
    out['bh']=np.array([[z['bh'] for z in r] for r in rows]).mean(0).reshape(3,5,2).tolist()
    for rid in ('138','173'):
        out[rid]={}
        for key in ['front','gain']:
            g=np.array([[z['runs'][rid][key] for z in r] for r in rows])
            assert g.shape==(16,3,5,2) and np.isfinite(g).all()
            d=g[:,:,:,0]-g[:,:,:,1]
            full=d[:,:2,:4].reshape(16,2,2,2)
            bg=full.mean((2,3));sd=full.mean((1,3));amp=full.mean((1,2))
            main=np.stack([bg[:,0]-bg[:,1],sd[:,1]-sd[:,0],amp[:,1]-amp[:,0]],1)
            add=np.stack([d[:,0,:4].mean(1)-d[:,2,:4].mean(1),d[:,2,:4].mean(1)-d[:,1,:4].mean(1),d[:,:2,3].mean(1)-d[:,:2,0].mean(1),
                     (full[:,:,1,1]-full[:,:,1,0]-full[:,:,0,1]+full[:,:,0,0]).mean(1)],1)
            rec=dict(g=g.mean(0).tolist(),delta=desc(d),main=desc(main,.05/12),aux=desc(add),relative=(d.mean(0)/g.mean(0)[:,:,1]).tolist())
            out[rid][key]=rec
            print(rid,key,'delta',np.round(d.mean(0),5),'main',np.round(main.mean(0),5),np.round(rec['main']['interval'],5),'aux',np.round(add.mean(0),5))
else:
    def fields(k,n):
        a=[z for b in range(0,n,8) for z in read(f'{k}_{b}')]
        assert [v['i'] for v in a]==list(range(4000+200*k,4000+200*k+n))
        return a
    cal=fields(0,128);test=fields(1,256)
    assert len({v['sha'] for v in cal+test})==384
    out['err']=max(v['err'] for v in cal+test)
    out['bh']=np.quantile([v['bh'] for v in test],[0,.5,1]).tolist()
    out['scale']=np.mean([v['scale'] for v in test],0).tolist()
    def arrays(rows,key):return np.array([r[key] for r in rows])
    def score(rows):return np.stack([arrays(rows,'proj'),arrays(rows,'peak')[...,0]],axis=2)
    c=score(cal)[:,0]
    cuts=np.sort(c,0)[-6]
    assert np.array_equal(cuts,read('cuts'))
    assert (p/'cuts.json').stat().st_mtime_ns<(p/'1_0.json').stat().st_mtime_ns
    a=score(test)
    assert np.isfinite(a).all() and a.shape==(256,4,2,2,7)
    loc=np.linalg.norm(arrays(test,'peak')[:,1,...,1:3]-arrays(test,'xy')[:,None,None,:],axis=-1)<=10
    ok=np.stack([np.ones_like(loc),loc],axis=1)
    def diff(v):return v[:,:,0].astype(float)-v[:,:,1]
    for name,cut in [('locked',cuts),('equal',np.sort(a[:,0],0)[-13])]:
        hit=(a[:,1]>cut)&ok
        fp=a[:,0]>cut
        if name=='equal':assert (fp.sum(0)==12).all()
        wins=(diff(hit)>0).sum(0)
        losses=(diff(hit)<0).sum(0)
        bs=[]
        for _ in range(100):
            ix=sample(256,100)
            thresh=np.partition((c[sample(128,100)] if name=='locked' else a[ix,0]),-6 if name=='locked' else -13,axis=1)[:,[-6 if name=='locked' else -13]]
            h0=((a[ix,1]>thresh)&ok[ix]).mean(1)
            bs.append(diff(h0))
        out[name]=dict(hit=hit.sum(0).tolist(),fp=fp.sum(0).tolist(),wins=wins.tolist(),losses=losses.tolist(),
            ci=np.quantile(np.concatenate(bs),[.00625,.99375],axis=0).tolist(),loc=loc.sum(0).tolist(),
            p=[[binomtest(int(x),int(x+y)).pvalue if x+y else 1 for x,y in zip(u,v)] for u,v in zip(wins,losses)],
            family=[hit[np.arange(256)//2%4==i].sum(0).tolist() for i in range(4)])
        print(name,'hit',hit.sum(0),'fp',fp.sum(0))
    clean=a[:,3,0]-a[:,2,0]
    noisy=a[:,1,0]-a[:,0,0]
    out['gain']=dict(clean=clean.mean(0).tolist(),noisy=noisy.mean(0).tolist(),cleanChange=desc(clean[:,0]-clean[:,1]),noisyChange=desc(noisy[:,0]-noisy[:,1]))
    out['coupling']=[float(spearmanr((clean[:,0]-clean[:,1])[:,j],(noisy[:,0]-noisy[:,1])[:,j]).statistic) for j in range(7)]
    llr=arrays(test,'llr')
    out['ideal']=dict(prefer=(llr[:,1]>llr[:,0]).sum(0).tolist(),pos=(llr[:,1]>0).sum(0).tolist(),fp=(llr[:,0]>0).sum(0).tolist())
    out['paired']=dict(prefer=(noisy>0).sum(0).tolist(),difference=desc((noisy[:,0]>0).astype(float)-(noisy[:,1]>0)))
    # Oracle background available only as a retrospective sensitivity analysis.
    oracle=a[:,:2,0]-a[:,2:3,0]
    thr=np.sort(oracle[:,0],0)[-13]
    found=oracle[:,1]>thr
    out['oracle']=dict(hit=found.sum(0).tolist(),diff=desc(found[:,0].astype(float)-found[:,1]))
    # A competitor 3 px away is inside the 10 px tolerance even if A is absent.
    nullmatch=np.linalg.norm(arrays(test,'peak')[:,0,...,1:3]-arrays(test,'xy')[:,None,None,:],axis=-1)<=10
    out['specificity']={}
    for label,c0 in [('locked',cuts[1]),('equal',np.sort(a[:,0,1],0)[-13])]:
        falsehit=(a[:,0,1]>c0)&nullmatch
        success=(a[:,1,1]>c0)&loc
        net=success.astype(float)-falsehit
        out['specificity'][label]=dict(falsehit=falsehit.sum(0).tolist(),excess=net.sum(0).tolist(),delta=desc(net[:,0]-net[:,1]))
    print('ideal',out['ideal'],'pair',out['paired']['prefer'],'clean',np.round(clean.mean(0),4))
    from scipy.stats import rankdata
    def auc(v):
        ranks=rankdata(np.concatenate([v[:,0],v[:,1]]),axis=0)
        return (ranks[256:].mean(0)-128.5)/256
    x=a[:,:,0]
    out['roc']=dict(auc=auc(x).tolist(),null=np.quantile(x[:,0],[.5,.9,.95,.99],axis=0).tolist(),
        hits={k:(x[:,1]>np.sort(x[:,0],0)[-k-1]).sum(0).tolist() for k in [3,12,25,51]})
    print('locked extra',out['specificity']['locked']['falsehit'])
if '--archive' in sys.argv:
    with (p/('summary.json' if factor else 'summary_v2.json')).open('x',encoding='utf8') as f:json.dump(out,f,allow_nan=False,indent=1)
