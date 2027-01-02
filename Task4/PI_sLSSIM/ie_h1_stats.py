"""CPU-only replay of H1, stdout JSON."""
from pathlib import Path
import json
import sqlite3
import hashlib
import numpy as np
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
arc = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p = arc/'contexth101'
files = {}


def sha(path):
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    files[path.relative_to(PROJECT_ROOT).as_posix()] = h
    return h


def read(path):
    sha(path)
    return json.loads(path.read_bytes())


def main():
    pr = read(p/'protocol.json')
    assert pr['plan']==sha(PROJECT_ROOT/'report/2027-01-01_IE_H1_plan.md')=='b94a0d1cbb6770d4998d8bdf82d3e2ae3790f922906dfaf9ce83026d8247e748'
    for name,h in pr['code'].items():
        assert sha(Path(__file__).with_name(name))==h,name
    assert sha(arc/'probecontrol01/probes.json')==pr['probe']
    assert sha(PROJECT_ROOT/'model/Task4/PI_sLSSIM/c32_aniso_diff_wiener_s42_20261226_105635.pth')==pr['weight']
    assert read(p/'complete.json')['ids']=={'173':1}
    db = sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True)
    assert db.execute('select count(*),count(model_psnr),count(model_ssim),count(squirrel_rse) from sim_metrics where run_id=1').fetchone()==(1024,)*4
    db.close()
    sha(p/'eval.db')
    rows = [v for j in range(0,256,8) for v in read(p/f'b{j}.json')]
    ids = np.arange(12000,12256)
    assert [v['i'] for v in rows]==ids.tolist() and len({v['sha'] for v in rows})==256
    err = max(v['err'] for v in rows)
    assert err<1e-8
    fam = ids//2%4
    z = np.array([v['z'] for v in rows]).reshape(256,2,2,8)
    assert np.isfinite(z).all()
    diff = z[:,None,1]-z[None,:,0]
    a = (diff>0)+.5*(diff==0)
    auc = a.mean((0,1))
    ranks = rankdata(np.concatenate([z[:,0],z[:,1]]),axis=0)
    np.testing.assert_allclose(auc,(ranks[256:].mean(0)-128.5)/256,atol=1e-13,rtol=0)
    rng = np.random.default_rng(701011)
    w = np.zeros((10000,256))
    for j in range(4):
        idx = rng.choice(np.flatnonzero(fam==j),(10000,64))
        np.add.at(w,(np.arange(10000)[:,None],idx),1/256)

    def stat(k):
        boot = ((w@k)*w).sum(1)
        return dict(ci=[float(k.mean()),*np.quantile(boot,[.025,.975]).tolist()],
                    distinct=float((k.sum()-k.trace())/(256*255)),
                    family=[float(k[fam==j][:,fam==j].mean()) for j in range(4)])
    names = pr['names']
    delta = a[:,:,0]-a[:,:,1]
    result = {n:dict(auc=auc[:,i].tolist(),delta=stat(delta[:,:,i])) for i,n in enumerate(names)}
    pairs = [(i,0) for i in range(1,8)]+[(2,3),(2,1),(5,2),(4,2),(3,6)]
    contrasts = {}
    for i,j in pairs:
        k = a[:,:,:,i]-a[:,:,:,j]
        contrasts[names[i]+'-'+names[j]] = dict(D=stat(k[:,:,0]-k[:,:,1]),near=stat(k[:,:,0]),far=stat(k[:,:,1]))
    sha(Path(__file__).resolve())
    print(json.dumps(dict(methods=result,contrasts=contrasts,max_err=err,sha256=files),indent=2,allow_nan=False))


if __name__=='__main__' and __debug__:
    main()
