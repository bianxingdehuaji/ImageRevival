"""Independent primary CI check by counting sorted negative scores."""
from pathlib import Path
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
p = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/contextk1run01'


def main():
    rows = sorted((v for f in p.glob('b[0-9]*.json') for v in json.loads(f.read_bytes())),key=lambda v:v['i'])
    lock = json.loads((p.parent/'contextk1lock01/lock.json').read_bytes())
    assert [v['i'] for v in rows]==[i for i in range(18000,18256) if i not in lock['excluded']]
    rng = np.random.default_rng(701031)
    result = np.zeros(10001)
    for fam in range(4):
        data = np.array([v['z'] for v in rows if v['family']==fam])
        n = len(data)
        indices = np.vstack([np.arange(n),rng.integers(0,n,size=(10000,n))])
        # Bin counts of resampled negatives, in ascending score order.
        for m,sign in [(2,1),(0,-1)]:
            for d,direction in [(0,1),(1,-1)]:
                neg,pos = data[:,d,m],data[:,2+d,m]
                unique, inv = np.unique(neg,return_inverse=True)
                count = np.zeros((len(indices),len(unique)+1),dtype=np.int32)
                row = np.arange(len(indices))[:,None]
                np.add.at(count,(row,inv[indices]+1),1)
                cum = count.cumsum(1)
                for side in ('left','right'):
                    loc = np.searchsorted(unique,pos,side=side)
                    result += sign*direction*cum[row,loc[indices]].sum(1)/(2*n*n*4)
    ci = [float(result[0]),*np.quantile(result[1:],[.025,.975]).tolist()]
    print('sorted-count primary',ci)
    reference = json.loads((p/'summary.json').read_bytes())
    np.testing.assert_allclose(ci,reference['gain']['contrasts']['out9-physical']['D']['macro'],atol=1e-12,rtol=0)
    print('verified locked scene IDs and primary interval')


if __name__=='__main__' and __debug__:
    main()
