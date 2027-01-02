"""Existing proposals and evidence summaries only, no prediction fitting."""
from pathlib import Path
import json
import hashlib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
arc = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
hashes = {}


def read(p):
    data = p.read_bytes()
    hashes[p.relative_to(PROJECT_ROOT).as_posix()] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def coverage():
    p = arc/'contextl2301'
    cut = read(p/'cuts.json')[3][0]
    rows = [v for b in range(4) for j in range(0,128,8) for v in read(p/f'1_{b}_{j}.json')]
    xy = np.array([v['xy'] for v in rows])
    q = np.array([v['proposals'] for v in rows])
    peaks = np.array([v['peaks'] for v in rows])[:,:,3,0]
    np.testing.assert_allclose(q[:,:,0,:2],peaks[:,:,1:])
    np.testing.assert_allclose(q[:,:,0,2],peaks[:,:,0])
    inside = np.linalg.norm(q[:,:,:,:2]-xy[:,None,None],axis=-1)<=10
    exceed = peaks[:,:,0]>cut
    hit = inside[:,1,0]&exceed[:,1]
    assert hit.sum()==99 and exceed[:,0].sum()==27
    out = []
    for sl in [slice(None)]+[slice(128*j,128*j+128) for j in range(4)]:
        out.append(dict(n=len(hit[sl]),locked=int(hit[sl].sum()),
                        coverage=np.maximum.accumulate(inside[sl],axis=2).sum(0).tolist(),
                        fp=int(exceed[sl,0].sum())))
    return out


def distance(batch):
    p = arc/f'context{batch}01'
    n = 256 if batch=='f' else 192
    rows = [v for j in range(0,n,8) for v in read(p/f'1_{j}.json')]
    bh = np.array([v['bh'] for v in rows])
    assert (bh>0).all()
    fam = np.array([v['i']//2%4 for v in rows])
    groups = [bh[fam==j] for j in range(4)]
    return dict(fields=list(rows[0]),q=[np.quantile(x,[0,.25,.5,.75,1]).tolist() for x in groups],
                common=[max(x.min() for x in groups),min(x.max() for x in groups)])


if __name__=='__main__':
    print(json.dumps(dict(J=coverage(),K={b:distance(b) for b in 'fg'},sha256=hashes),indent=2))
