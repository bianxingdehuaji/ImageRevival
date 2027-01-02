"""Independent primary CI check by counting sorted negative scores."""
from pathlib import Path
import json
import sqlite3
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
p = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/contexti101'


def main():
    db = sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True)
    names = db.execute('select sample_name from sim_metrics where run_id=1').fetchall()
    assert len(names)==1536 and set(names)=={(f'1_{i}_{k}',) for i in range(15000,15256) for k in range(6)}
    db.close()
    rows = sorted((v for f in p.glob('b[0-9]*.json') for v in json.loads(f.read_bytes())),key=lambda v:v['i'])
    assert [v['i'] for v in rows]==list(range(15000,15256))
    rng = np.random.default_rng(701021)
    result = np.zeros(10001)
    for fam in range(4):
        data = np.array([v['z'] for v in rows if v['family']==fam])
        indices = np.vstack([np.arange(64),rng.integers(0,64,size=(10000,64))])
        # Bin counts of resampled negatives, in ascending score order.
        for m,sign in [(2,1),(0,-1)]:
            for d,direction in [(0,1),(2,-1)]:
                neg,pos = data[:,d,m],data[:,3+d,m]
                unique, inv = np.unique(neg,return_inverse=True)
                count = np.zeros((len(indices),len(unique)+1),dtype=np.int32)
                row = np.arange(len(indices))[:,None]
                np.add.at(count,(row,inv[indices]+1),1)
                cum = count.cumsum(1)
                for side in ('left','right'):
                    loc = np.searchsorted(unique,pos,side=side)
                    result += sign*direction*cum[row,loc[indices]].sum(1)/(2*64*64*4)
    ci = [float(result[0]),*np.quantile(result[1:],[.025,.975]).tolist()]
    print('sorted-count primary',ci)
    reference = json.loads((p/'summary.json').read_bytes())
    np.testing.assert_allclose(ci,reference['gain']['contrasts']['out9-physical']['D']['macro'],atol=1e-12,rtol=0)
    print('verified all 1536 sample IDs and primary interval')


if __name__=='__main__' and __debug__:
    main()
