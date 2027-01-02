"""Read-only I1 block inference. No model dependencies."""
import json
import sqlite3
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
arc = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p = arc/'contexti101'
dev = arc/'contexti1dev01'
manifest = {}


def digest(f):
    val = sha256(f.read_bytes()).hexdigest()
    manifest[f.relative_to(PROJECT_ROOT).as_posix()] = val
    return val


def read(f):
    digest(f)
    return json.loads(f.read_bytes())


def validate(rows,start,n):
    assert [r['i'] for r in rows]==list(range(start,start+n))
    for r in rows:
        assert r['ok'] and r['family']==r['i']//2%4
        assert 0<r['limits'][0]<r['limits'][1]<1 and .02<=min(r['amp'])<=max(r['amp'])<=.24
        assert max(r['bounds'][0])<=1.5<=min(r['bounds'][1])
        np.testing.assert_allclose(np.sum(r['dir'],1),r['bh'],rtol=0,atol=1e-12)
        assert max(abs(np.array(r['bh'])/1.5-1))<1e-8
        assert np.all(np.array(r['dir'])>=0) and 0<=min(r['bright'])<=max(r['bright'])<=1.50000002
    return max(abs(x/1.5-1) for r in rows for x in r['bh'])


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
                distinct=float(np.mean([(a.sum()-a.trace())/(64*63) for a in blocks])),
                pooled=float(k.mean()))


def analyse(z,names,groups,w):
    d = z[:,None,1]-z[None,:,0]
    a = (d>0)+.5*(d==0)
    for g in groups+[np.arange(256)]:
        n = len(g)
        ranks = rankdata(np.concatenate([z[g,0],z[g,1]]),axis=0)
        np.testing.assert_allclose(a[np.ix_(g,g)].mean((0,1)),(ranks[n:].mean(0)-(n+1)/2)/n,
                                   rtol=0,atol=1e-13)
    macro = np.mean([a[np.ix_(g,g)].mean((0,1)) for g in groups],0)
    delta = a[:,:,0]-a[:,:,2]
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
    assert pr['plan']==digest(PROJECT_ROOT/'report/2027-01-01_IE_I1_plan.md')=='f58d3950a013f17985e5a60c462c595f6589f261f1c80adf835556ec7e154968'
    for name,h in pr['code'].items():
        assert digest(Path(__file__).with_name(name))==h,name
    assert digest(arc/'probecontrol01/probes.json')==pr['probe']
    assert digest(PROJECT_ROOT/'model/Task4/PI_sLSSIM/c32_aniso_diff_wiener_s42_20261226_105635.pth')==pr['weight']
    assert read(dev/'gate.json')['passed'] and read(dev/'protocol.json')['code']==pr['code']['ie_i1_physics.py']
    dv = read(dev/'fields.json')
    dev_err = validate(dv,14000,32)
    assert read(p/'complete.json')['ids']=={'173':1}
    db = sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True)
    assert db.execute('select count(*),count(model_psnr),count(model_ssim),count(squirrel_rse),count(model_nrmse) from sim_metrics where run_id=1').fetchone()==(1536,)*5
    db.close()
    digest(p/'eval.db')
    rows = [r for j in range(0,256,8) for r in read(p/f'b{j}.json')]
    err = validate(rows,15000,256)
    assert len({r['clean_sha'] for r in rows+dv})==288 and len({r['sha'] for r in rows})==256
    z = np.array([r['z'] for r in rows]).reshape(256,2,3,8)
    assert np.isfinite(z).all() and pr['names']=='physical native out9 front9 rg5 relu front llr'.split()
    groups = [np.flatnonzero(np.arange(15000,15256)//2%4==j) for j in range(4)]
    rng = np.random.default_rng(701021)
    w = np.zeros((10000,256))
    for g in groups:
        np.add.at(w,(np.arange(10000)[:,None],rng.choice(g,(10000,64))),1/64)
    result = dict(dev_err=dev_err,err=err,gain=analyse(z,pr['names'],groups,w))
    arr = lambda key: np.array([r[key] for r in rows])
    z[...,:7] *= arr('norm')[:,None,:,None]
    result['unit'] = analyse(z,pr['names'],groups,w)
    shares = arr('dir')/arr('bh')[:,:,None]
    result['K'] = {}
    for key,v in [('amp',arr('amp')),('concentration',(shares**2).sum(2)),
                  ('bright_fraction',arr('bright')/arr('bh')),('local_sd',arr('local_sd'))]:
        result['K'][key] = [np.quantile(v[g],[0,.5,1],axis=0).tolist() for g in groups+[np.arange(256)]]
    digest(Path(__file__).resolve())
    print(json.dumps(dict(result,sha256=manifest),allow_nan=False,indent=2))


if __name__=='__main__' and __debug__:
    main()
