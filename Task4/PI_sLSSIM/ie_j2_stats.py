"""CPU replay of independent area-constrained triage. No generation."""
from pathlib import Path
import sqlite3
import hashlib
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARC = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
manifest = {}
seen = set()
names = 'risk physical native bright dark texture smooth mod lowMod poissonMCNR lowMCNR'.split()


def sha(f):
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    manifest[f.relative_to(PROJECT_ROOT).as_posix()] = h
    return h


def read(f):
    sha(f)
    return json.loads(f.read_bytes())


def data(formal):
    p = ARC/('contextj2test01' if formal else 'contextj1dev01')
    pr = read(p/'protocol.json')
    assert pr['plan']==sha(PROJECT_ROOT/'report/2027-01-01_IE_J1_plan.md')=='76ae52f36ca632c0b97e0b2623c54619d041bf93a0840f890bbb02c3faca81b5'
    assert pr['script']==sha(Path(__file__).with_name('ie_j1.py'))=='9b3248813f200bfd2d8b802bb1dad1944bde6df493910e6d1999e204016f5d12'
    assert pr['weight']==sha(PROJECT_ROOT/'model/Task4/PI_sLSSIM/c32_aniso_diff_wiener_s42_20261226_105635.pth')
    for f,h in pr['code'].items():
        assert sha(Path(__file__).with_name(f))==h
    assert pr['names']==names and read(p/'complete.json')['ids']=={'173':1}
    assert pr['sizes']==([64,128] if formal else [32,16])
    assert pr['offsets']==([52000,54000] if formal else [50000,51000])
    if formal:
        assert pr['gate']==sha(ARC/'contextj1dev01/gate.json')
    sample_ids = set()
    fields = []
    for t,(size,off) in enumerate(zip(pr['sizes'],pr['offsets'])):
        group = []
        for bg in range(4):
            for k in range(0,size,8):
                f = p/f'{t}_{bg}_{k}.json'
                assert ((p/'cut.json').stat().st_mtime_ns<f.stat().st_mtime_ns)==bool(t)
                block = read(f)
                assert len(block)==8
                for j,v in enumerate(block):
                    assert v['i']==off+k+j and v['bg']==bg and v['sha'] not in seen
                    seen.add(v['sha'])
                    rank = np.array(v['rank'])
                    assert rank.shape==(1+t,len(names)) and 0<=rank.min() and rank.max()<16384
                    assert np.isfinite(v['score']).all() and max(map(abs,v['xy']))<64
                    for q in range(t+1):
                        sample_ids.add(f"{bg}_{v['i']}_{q}")
                    group.append(v)
        fields.append(group)
    db = sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True)
    m = db.execute('select sample_name, model_psnr,model_ssim,model_nrmse,squirrel_rse from sim_metrics where run_id=1').fetchall()
    db.close()
    sha(p/'eval.db')
    assert len(m)==len(sample_ids) and {r[0] for r in m}==sample_ids and np.isfinite([r[1:] for r in m]).all()
    cal,test = fields
    c = np.array([r['score'][0] for r in cal])
    k = int(.05*(len(c)+1))
    cut = np.sort(c)[-k]
    assert cut==read(p/'cut.json')['cut']
    scores = np.array([r['score'] for r in test])
    fp,tp = (scores>cut).sum(0).tolist()
    if not formal:
        gate = read(p/'gate.json')
        assert (fp,tp)==(gate['fp'],gate['tp']) and gate['passed'] and fp<=12 and 7<=tp<=57
    return c,k,cut,scores,np.array([r['rank'] for r in test]),dict(cut=cut,fp=fp,tp=tp,n=len(test))


def stats():
    dev = data(False)[-1]
    c,k,cut,scores,ranks,result = data(True)
    y = scores[:,1]
    miss = y<=cut
    hit = (ranks<1638).astype(int)
    pos,neg = hit[:,1],hit[:,0]
    def counts(mask):
        z = pos[mask]
        return dict(n=int(mask.sum()),miss=int(miss[mask].sum()),fp=int((scores[mask,0]>cut).sum()),
                    all_pos=z.sum(0).tolist(),all_neg=neg[mask].sum(0).tolist(),
                    pos=pos[mask&miss].sum(0).tolist(),neg=neg[mask&miss].sum(0).tolist(),
                    risk_only=int((mask&miss&(pos[:,0]>pos[:,1])).sum()),
                    physical_only=int((mask&miss&(pos[:,1]>pos[:,0])).sum()))
    result['overall'] = counts(np.ones(len(y),bool))
    ids = np.arange(len(y))
    for name,label in [('bg',ids//128),('family',ids//2%4),('amplitude',ids%2)]:
        result[name] = [counts(label==j) for j in np.unique(label)]
    rng = np.random.default_rng(701041)
    def draw(n):
        v = np.arange(n)
        strata = (v//(n//4))*8+v%8
        return np.hstack([rng.choice(v[strata==j],(10000,n//32)) for j in range(32)])
    ic,it = draw(len(c)),draw(len(y))
    threshold = np.partition(c[ic],-k,axis=1)[:,-k]
    flags = y[it]<=threshold[:,None]
    w = np.zeros((len(it),len(y)))
    np.add.at(w,(np.arange(len(it))[:,None],it),flags)
    assert w.sum(1).min()>0
    w /= w.sum(1,keepdims=True)
    def ci(diff):
        return [float(diff[miss].mean()),*np.quantile(w@diff,[.025,.975]).tolist()]
    result['diff'] = {name:ci(pos[:,0]-pos[:,j]) for j,name in enumerate(names[1:],1)}
    net = pos-neg
    result['net_diff'] = ci(net[:,0]-net[:,1])
    result['fixed_cut'] = [float(x) for x in np.quantile(
        (miss[it]*(pos[:,0]-pos[:,1])[it]).sum(1)/miss[it].sum(1),[.025,.975])]
    result['areas'] = {str(k):[(ranks[miss,q]<k).sum(0).tolist() for q in (0,1)] for k in (819,1638,3276)}
    sha(Path(__file__).resolve())
    print(json.dumps(dict(dev=dev,names=names,test=result,sha256=manifest),indent=2,allow_nan=False))


if __name__=='__main__' and __debug__:
    stats()
