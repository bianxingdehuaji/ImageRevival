"""Read-only K1 block inference. No model dependencies."""
import json
import sqlite3
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
arc = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p = arc/'contextk1run01'
dev = arc/'contextk1lock01'
manifest = {}


def digest(f):
    val = sha256(f.read_bytes()).hexdigest()
    manifest[f.relative_to(PROJECT_ROOT).as_posix()] = val
    return val


def read(f):
    digest(f)
    return json.loads(f.read_bytes())


def verify(v):
    x = np.array(v['features'])
    assert x.shape==(48,5) and np.isfinite(x).all()
    best = 0.
    pair = []
    for i in range(48):
        good = (np.abs(x[:,1:]-x[i,1:])<=[.005,.005,.02,.02]).all(1)
        g = np.where(good,x[i,0]-x[:,0],-1.)
        if g.max()>best:
            best = g.max()
            pair = [i,int(g.argmax())]
    assert pair==v['pair']
    assert v['family']==v['i']//2%4
    assert min(v['amp'])>=.02 and max(v['amp'])<=.24
    np.testing.assert_allclose(np.sum(v['dir'],1),v['bh'],atol=1e-12,rtol=0)
    assert v['ok']==(0<v['limits'][0]<v['limits'][1]<1 and max(abs(np.array(v['bh'])/1.5-1))<1e-8)
    return v['ok'] and bool(pair)


def stat(k,groups,weights):
    def estimate(a,w):
        return ((w@a)*w).sum(1)
    def ci(point,samples):
        return [float(point),*np.quantile(samples,[.025,.975]).tolist()]
    blocks = [k[np.ix_(g,g)] for g in groups]
    pts = np.array([a.mean() for a in blocks])
    boot = np.array([estimate(a,w[:,g]) for a,w,g in zip(blocks,[weights]*4,groups)])
    return dict(macro=ci(pts.mean(),boot.mean(0)),family=[ci(x,y) for x,y in zip(pts,boot)],
                omit=[ci(np.delete(pts,j).mean(),np.delete(boot,j,axis=0).mean(0)) for j in range(4)],
                distinct=float(np.mean([(a.sum()-a.trace())/(len(a)*(len(a)-1)) for a in blocks])),
                pooled=float(k.mean()))


def analyse(z,names,groups,w):
    d = z[:,None,1]-z[None,:,0]
    a = (d>0)+.5*(d==0)
    for g in groups+[np.arange(len(z))]:
        n = len(g)
        ranks = rankdata(np.concatenate([z[g,0],z[g,1]]),axis=0)
        np.testing.assert_allclose(a[np.ix_(g,g)].mean((0,1)),(ranks[n:].mean(0)-(n+1)/2)/n,
                                   rtol=0,atol=1e-13)
    macro = np.mean([a[np.ix_(g,g)].mean((0,1)) for g in groups],0)
    delta = a[:,:,0]-a[:,:,1]
    methods = {name:dict(auc=macro[:,j].tolist(),pooled=a[:,:,:,j].mean((0,1)).tolist(),
                         delta=stat(delta[:,:,j],groups,w)) for j,name in enumerate(names)}
    contrasts = {}
    for i,j in [(i,0) for i in range(1,8)]+[(2,3),(2,1),(5,2),(4,2),(4,3),(2,7)]:
        line = macro[:,i]-macro[:,j]
        contrasts[names[i]+'-'+names[j]] = dict(gap=line.tolist(),
             D=stat(delta[:,:,i]-delta[:,:,j],groups,w))
    return dict(methods=methods,contrasts=contrasts)


def main():
    pr = read(p/'protocol.json')
    assert pr['plan']==digest(PROJECT_ROOT/'report/2027-01-01_IE_K1_plan.md')=='d88bfa33f25083e35c9901ada555824aaffa8749d93ef3d151e3c96432ce8659'
    for name,h in pr['code'].items():
        assert digest(Path(__file__).with_name(name))==h,name
    assert digest(arc/'probecontrol01/probes.json')==pr['probe']
    assert digest(PROJECT_ROOT/'model/Task4/PI_sLSSIM/c32_aniso_diff_wiener_s42_20261226_105635.pth')==pr['weight']
    lock = read(dev/'lock.json')
    assert digest(dev/'lock.json')==pr['lock'] and lock['passed']
    for f,val in lock['inputs'].items():
        assert digest(dev/f)==val
    assert read(dev/'protocol.json')['plan']==pr['plan']
    assert read(dev/'protocol.json')['grid']==pr['code']['ie_k1_grid.py']
    grid = [v for j in range(0,256,8) for v in read(dev/f'c{j}.json')]
    assert [v['i'] for v in grid]==list(range(18000,18256))
    good = [v for v in grid if verify(v)]
    assert [v['i'] for v in grid if not v['ok'] or not v['pair']]==lock['excluded']
    rows = [v for j in range(0,256,8) for v in read(p/f'b{j}.json')]
    assert [v['i'] for v in rows]==[v['i'] for v in good]
    n = len(rows)
    assert len({v['sha'] for v in rows})==n and len({v['clean_sha'] for v in grid})==256
    for v,r in zip(good,rows):
        assert r['ok'] and v['pair']==r['pair'] and v['family']==r['family']
        for key in ['amp','features','dir','norm']:
            np.testing.assert_allclose(np.array(v[key])[v['pair']],r[key],atol=1e-9,rtol=0)
    assert read(p/'complete.json')['ids']=={'173':1}
    db = sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True)
    records = db.execute('select sample_name,model_psnr,model_ssim,squirrel_rse,model_nrmse from sim_metrics where run_id=1').fetchall()
    assert len(records)==4*n and np.isfinite(np.array([q[1:] for q in records])).all()
    assert {q[0] for q in records}=={f"1_{v['i']}_{j}" for v in rows for j in range(4)}
    db.close()
    digest(p/'eval.db')
    arr = lambda key: np.array([r[key] for r in rows])
    z = arr('z').reshape(n,2,2,8)
    assert np.isfinite(z).all() and pr['names']=='physical native out9 front9 rg5 relu front llr'.split()
    groups = [np.flatnonzero(arr('family')==j) for j in range(4)]
    assert list(map(len,groups))==lock['counts'] and min(lock['counts'])>=60
    gap = arr('features')[:,0]-arr('features')[:,1]
    medians = [float(np.median(gap[g,0])) for g in groups]
    np.testing.assert_allclose(medians,lock['gaps'],atol=1e-9)
    assert sum(x>=.005 for x in medians)>=3
    rng = np.random.default_rng(701031)
    w = np.zeros((10000,n))
    for g in groups:
        np.add.at(w,(np.arange(10000)[:,None],rng.choice(g,(10000,len(g)))),1/len(g))
    result = dict(counts=lock['counts'],err=float(abs(arr('bh')/1.5-1).max()),
                  gain=analyse(z,pr['names'],groups,w))
    z[...,:7] *= arr('norm')[:,None,:,None]
    result['unit'] = analyse(z,pr['names'],groups,w)
    dirs = (arr('dir')/1.5)**2
    diffs = np.column_stack([gap,arr('amp')[:,0]-arr('amp')[:,1],dirs[:,0].sum(1)-dirs[:,1].sum(1)])
    result['balance'] = [dict(mean=diffs[g].mean(0).tolist(),median=np.median(diffs[g],0).tolist(),
                              maximum=abs(diffs[g]).max(0).tolist()) for g in groups+[np.arange(n)]]
    digest(Path(__file__).resolve())
    print(json.dumps(dict(result,sha256=manifest),allow_nan=False,indent=2))


if __name__=='__main__' and __debug__:
    main()
