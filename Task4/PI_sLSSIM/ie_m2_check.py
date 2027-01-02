"""Independent primary CI check by counting sorted negative scores."""
from pathlib import Path
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
p = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/contextm201'


def main():
    rows = sorted((v for f in p.glob('b[0-9]*.json') for v in json.loads(f.read_bytes())),key=lambda v:v['i'])
    assert [r['i'] for r in rows]==list(range(22000,22256))
    rows = [r for r in rows if r['ok']]
    rng = np.random.default_rng(701051)
    result = np.zeros((10001,6,2))
    for fam in range(4):
        data = np.array([v['z'] for v in rows if v['family']==fam])
        n = len(data)
        indices = np.vstack([np.arange(n),rng.integers(0,n,size=(10000,n))])
        # Bin counts of resampled negatives, in ascending score order.
        for m in range(6):
            for d in range(2):
                neg,pos = data[:,d,m],data[:,2+d,m]
                unique, inv = np.unique(neg,return_inverse=True)
                count = np.zeros((len(indices),len(unique)+1),dtype=np.int32)
                row = np.arange(len(indices))[:,None]
                np.add.at(count,(row,inv[indices]+1),1)
                cum = count.cumsum(1)
                for side in ('left','right'):
                    loc = np.searchsorted(unique,pos,side=side)
                    result[:,m,d] += cum[row,loc[indices]].sum(1)/(2*n*n*4)
    reference = json.loads((p/'summary.json').read_bytes())
    delta = result[:,:,0]-result[:,:,1]
    def check(values,expected,adjusted=False):
        ci = np.quantile(values[1:],[.00625,.99375] if adjusted else [.025,.975])
        if not adjusted:
            ci = np.r_[values[0],ci]
        np.testing.assert_allclose(ci,expected,atol=1e-12,rtol=0)
    for i,name in enumerate(['physical','Full9','DFCAN','Two','MW','Aniso']):
        method = reference['gain']['methods'][name]
        check(result[:,i,1],method['far']['macro'])
        check(delta[:,i],method['delta']['macro'])
        if i:
            d = reference['gain']['contrasts'][name+'-physical']['D']
            check(delta[:,i]-delta[:,0],d['macro'])
            check(delta[:,i]-delta[:,0],d['adjusted'],True)
    print('Verified scene IDs, far, delta, D and adjusted intervals by sorted negative counts.')


if __name__=='__main__' and __debug__:
    main()
