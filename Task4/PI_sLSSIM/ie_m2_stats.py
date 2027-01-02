"""Read-only M2 block inference. No model dependencies."""
import json
import sqlite3
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
arc = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p = arc/'contextm201'
manifest = {}


def digest(f):
    val = sha256(f.read_bytes()).hexdigest()
    manifest[f.relative_to(PROJECT_ROOT).as_posix()] = val
    return val


def read(f):
    digest(f)
    return json.loads(f.read_bytes())


def stat(k,groups,weights):
    def estimate(a,w):
        return ((w@a)*w).sum(1)
    def ci(point,samples):
        return [float(point),*np.quantile(samples,[.025,.975]).tolist()]
    blocks = [k[np.ix_(g,g)] for g in groups]
    pts = np.array([a.mean() for a in blocks])
    boot = np.array([estimate(a,w[:,g]) for a,w,g in zip(blocks,[weights]*4,groups)])
    return dict(adjusted=np.quantile(boot.mean(0),[.00625,.99375]).tolist(),
                macro=ci(pts.mean(),boot.mean(0)),family=[ci(x,y) for x,y in zip(pts,boot)],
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
                         far=stat(a[:,:,1,j],groups,w),delta=stat(delta[:,:,j],groups,w)) for j,name in enumerate(names)}
    contrasts = {}
    pairs = [(i,0) for i in range(1,len(names))]
    pairs += [(i,j) for i in range(1,6) for j in range(i+1,6)]
    for i,j in pairs+[(3,7),(4,8),(5,9),(10,3),(11,5)]:
        line = macro[:,i]-macro[:,j]
        contrasts[names[i]+'-'+names[j]] = dict(gap=line.tolist(),
             D=stat(delta[:,:,i]-delta[:,:,j],groups,w))
    return dict(methods=methods,contrasts=contrasts)


def main():
    pr = read(p/'protocol.json')
    assert pr['plan']==digest(PROJECT_ROOT/'report/2027-01-01_IE_M2_plan.md')=='f7e5227138b49a909ac3c02cf3ed8fdecaef4b982afcf5d325b58288df23df72'
    for name,h in pr['code'].items():
        assert digest(Path(__file__).with_name(name))==h,name
    assert digest(arc/'probecontrol01/probes.json')==pr['probe']
    rows = [r for i in range(0,256,8) for r in read(p/f'b{i}.json')]
    assert [r['i'] for r in rows]==list(range(22000,22256))
    assert len({r['clean_sha'] for r in rows})==256
    for r in rows:
        assert r['family']==r['i']//2%4
        np.testing.assert_allclose(np.sum(r['dir'],1),r['bh'],atol=1e-12,rtol=0)
        valid = (0<r['limits'][0]<r['limits'][1]<1 and max(abs(np.array(r['bh'])/1.5-1))<1e-8
                 and max(r['bounds'][0])<=1.5<=min(r['bounds'][1]))
        assert valid==r['ok']==('z' in r)
        if valid:
            assert .02<=min(r['amp'])<=max(r['amp'])<=.24
    excluded = [r['i'] for r in rows if not r['ok']]
    rows = [r for r in rows if r['ok']]
    n = len(rows)
    assert len({r['sha'] for r in rows})==n
    ids = read(p/'complete.json')['ids']
    assert ids=={'136':1,'137':2,'138':3,'199':4,'173':5}
    db = sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True)
    assert db.execute('pragma integrity_check').fetchall()==[('ok',)]
    assert db.execute('select count(*) from sim_metrics').fetchone()==(4*n*5,)
    for parent,rid in ids.items():
        path,cfg = db.execute('select ckpt_path,loss_config from sim_runs where run_id=?',(rid,)).fetchone()
        assert digest(PROJECT_ROOT/path)==pr['weights'][parent] and 'R221='+parent in cfg
        records = db.execute('select sample_name,model_psnr,model_ssim,squirrel_rse,model_nrmse from sim_metrics where run_id=?',(rid,)).fetchall()
        assert len(records)==4*n and np.isfinite(np.array([q[1:] for q in records])).all()
        assert {q[0] for q in records}=={f"1_{v['i']}_{j}" for v in rows for j in range(4)}
    db.close()
    digest(p/'eval.db')
    arr = lambda key: np.array([r[key] for r in rows])
    names = pr['names']
    assert names=='physical Full9 DFCAN Two MW Aniso LLR Demod W05 W04 Two9 Aniso9'.split()
    z = arr('z').reshape(n,2,2,len(names))
    assert np.isfinite(z).all()
    groups = [np.flatnonzero(arr('family')==j) for j in range(4)]
    counts = list(map(len,groups))
    assert min(counts)>=60
    rng = np.random.default_rng(701051)
    w = np.zeros((10000,n))
    for g in groups:
        np.add.at(w,(np.arange(10000)[:,None],rng.choice(g,(10000,len(g)))),1/len(g))
    gain = analyse(z,names,groups,w)
    gates = {}
    for name in names[1:6]:
        d = gain['contrasts'][name+'-physical']['D']
        gates[name] = (d['macro'][2]<0 if name=='Aniso' else
                       d['adjusted'][1]<0 and gain['methods'][name]['far']['macro'][1]>.5)
    cross = gates['Aniso'] and gates['DFCAN'] and any(gates[k] for k in ['Full9','Two','MW'])
    result = dict(counts=counts,excluded=excluded,err=float(abs(arr('bh')/1.5-1).max()),
                  gates=gates,cross=cross,gain=gain)
    z[...,[i for i in range(len(names)) if i!=6]] *= arr('norm')[:,None,::2,None]
    result['unit'] = analyse(z,names,groups,w)
    digest(Path(__file__).resolve())
    print(json.dumps(dict(result,sha256=manifest),allow_nan=False,indent=2))


if __name__=='__main__' and __debug__:
    main()
