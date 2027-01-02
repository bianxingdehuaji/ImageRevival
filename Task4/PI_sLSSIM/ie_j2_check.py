"""Independent direct-index bootstrap using scalar J2 records only."""
from pathlib import Path
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
p = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/contextj2test01'


def strata(t):
    groups = [[] for _ in range(32)]
    for f in p.glob(f'{t}_*.json'):
        for row in json.loads(f.read_bytes()):
            groups[row['bg']*8+row['i']%8].append(row)
    return [sorted(g,key=lambda r:r['i']) for g in groups]


def main():
    rng = np.random.default_rng(701041)
    cal,test = strata(0),strata(1)
    scores = np.array([[r['score'][0] for r in g] for g in cal])
    assert scores.shape==(32,8)
    indices = np.stack([rng.integers(8,size=(10000,8)) for g in cal],axis=1)
    boot = scores[np.arange(32)[None,:,None],indices].reshape(10000,-1)
    cuts = np.sort(boot,axis=1)[:,-12]
    threshold = sorted(scores.ravel(),reverse=True)[11]
    cases = np.array([[(r['score'][1],int(r['rank'][1][0]<1638)-int(r['rank'][1][1]<1638))
                       for r in g] for g in test])
    assert cases.shape==(32,16,2)
    draws = np.stack([rng.integers(16,size=(10000,16)) for g in test],axis=1)
    observed = cases[:,:,1][cases[:,:,0]<=threshold]
    samples = []
    for i in range(0,10000,250):
        values = cases[np.arange(32)[None,:,None],draws[i:i+250]]
        missed = values[...,0]<=cuts[i:i+250,None,None]
        samples.extend((values[...,1]*missed).sum((1,2))/missed.sum((1,2)))
    interval = [float(observed.mean()),*np.percentile(samples,[2.5,97.5]).tolist()]
    print('threshold, missed, risk-only, physical-only, CI',threshold,len(observed),
          (observed>0).sum(),(observed<0).sum(),interval)
    ref = json.loads((p/'summary.json').read_bytes())['test']
    assert len(observed)==ref['overall']['miss'] and threshold==ref['cut']
    np.testing.assert_allclose(interval,ref['diff']['physical'],rtol=0,atol=1e-12)


if __name__=='__main__' and __debug__:
    main()
