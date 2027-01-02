"""Read-only far gate. Does not import simulation or neural code."""
from pathlib import Path
import sqlite3
from hashlib import sha256
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
root = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p = root/'contextmatch173dev01'
manifest = {}


def digest(f):
    value = sha256(f.read_bytes()).hexdigest()
    manifest[f.relative_to(PROJECT_ROOT).as_posix()] = value
    return value


def read(f):
    digest(f)
    return json.loads(f.read_bytes())


def auc(neg,pos,idx):
    # Independently check the weighted pair matrix against sorted negative counts.
    n = len(neg)
    cmp = (pos[:,None]>neg)+.5*(pos[:,None]==neg)
    row = np.arange(len(idx))[:,None]
    w = np.zeros((len(idx),n))
    np.add.at(w,(row,idx),1)
    values = ((w@cmp)*w).sum(1)/(n*n)
    unique,rank = np.unique(neg,return_inverse=True)
    freq = np.zeros((len(idx),len(unique)+1),dtype=np.int32)
    np.add.at(freq,(row,rank[idx]+1),1)
    cum = freq.cumsum(1)
    counts = sum(cum[row,np.searchsorted(unique,pos,side=side)[idx]].sum(1) for side in ('left','right'))
    np.testing.assert_allclose(values,counts/(2*n*n),rtol=0,atol=1e-13)
    return values


def interval(x,tail=.025):
    return [float(x[0]),*np.quantile(x[1:],[tail,1-tail],method='linear').tolist()]


def gate(values):
    a,b = values.T
    A,B = interval(a),interval(b)
    gap = interval(b-a,.05)
    criteria = dict(internal=.65<=min(A[1],B[1]) and max(A[2],B[2])<=.90,
                    overlap=max(A[1],B[1])<=min(A[2],B[2]),point=abs(gap[0])<=.02,
                    paired=gap[1]>-.04 and gap[2]<.04)
    return dict(physical=A,out9=B,gap=gap,criteria=criteria,passed=all(criteria.values()))


def main():
    assert not (p/'STOP.json').exists()
    assert read(p/'complete.json')['ids']=={'173':1}
    pr = read(p/'protocol.json')
    assert digest(PROJECT_ROOT/'log/2027-01-01_Task4_IE_NI_builder_response.md')==pr['plan']
    assert digest(root/'contexti101/protocol.json')==pr['i1']
    assert digest(root/'probecontrol01/probes.json')==pr['probe']
    for f,val in pr['code'].items():
        assert digest(Path(__file__).with_name(f))==val
    levels = pr['levels']
    assert levels==[90,180,360,540] and pr['rows']==['negative40','positive40']
    assert pr['columns']==['physical','out9']
    rows = [r for j in range(0,512,8) for r in read(p/f'b{j}.json')]
    assert [r['i'] for r in rows]==list(range(60000,60512))
    assert len({s for r in rows for s in r['stacks']})==4096
    assert len({r['clean_sha'] for r in rows})==512
    for r in rows:
        assert r['seeds']==[901000000+10*r['i']+j for j in range(4)]
        assert r['family']==r['i']//2%4 and r['ok'] and len(r['stacks'])==8
        assert .02<=min(r['amp'])<=max(r['amp'])<=.24 and 0<r['limits'][0]<r['limits'][1]<1
        np.testing.assert_allclose(np.sum(r['dir'],1),r['bh'],rtol=0,atol=1e-12)
    err = float(np.max(np.abs(np.array([r['bh'] for r in rows])/1.5-1)))
    assert err<1e-8
    db = sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True)
    assert db.execute('pragma integrity_check').fetchall()==[('ok',)]
    [(path,)] = db.execute('select ckpt_path from sim_runs where run_id=1').fetchall()
    assert digest(PROJECT_ROOT/path)==pr['weight']
    records = db.execute('select run_id,eval_split,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse from sim_metrics').fetchall()
    assert len(records)==4096 and np.isfinite([r[3:] for r in records]).all()
    assert {r[:3] for r in records}=={(1,p.name,f'{n}_{i}_{d}') for n in levels for i in range(60000,60512) for d in range(2)}
    db.close()
    digest(p/'eval.db')
    rng = np.random.default_rng(701061)
    batches = []
    for family in range(4):
        z = np.array([r['z'] for r in rows if r['family']==family])
        assert z.shape==(128,4,2,2) and np.isfinite(z).all()
        idx = np.vstack([np.arange(128),rng.integers(0,128,size=(10000,128))])
        batches.append(np.stack([auc(z[:,j,0,k],z[:,j,1,k],idx) for j in range(4) for k in range(2)],1).reshape(10001,4,2))
    macro = np.mean(batches,axis=0)
    gates = {n:gate(macro[:,j]) for j,n in enumerate(levels)}
    good = [(abs(macro[0,j].mean()-.80),n) for j,n in enumerate(levels) if gates[n]['passed']]
    selected = min(good)[1] if good else None
    digest(Path(__file__).resolve())
    print(json.dumps(dict(gates=gates,selected=selected,status='LOCK' if good else 'STOP',
                     families=np.array(batches)[:,0].tolist(),error=err,sha256=manifest),
                     allow_nan=False,indent=2))


if __name__=='__main__' and __debug__:
    main()
