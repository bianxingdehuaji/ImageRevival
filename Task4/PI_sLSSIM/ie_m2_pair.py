"""Exploratory matched-background preference. This is not a single-stack AUC."""
from pathlib import Path
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
p = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/contextm201'


def main():
    ref = json.loads((p/'summary.json').read_bytes())
    rows = [r for i in range(0,256,8) for r in json.loads((p/f'b{i}.json').read_bytes()) if r['ok']]
    names = json.loads((p/'protocol.json').read_bytes())['names']
    fam = np.array([r['family'] for r in rows])
    z = np.array([r['z'] for r in rows])
    diff = z[:,2:]-z[:,:2]
    pref = (diff>0)+.5*(diff==0)
    rng = np.random.default_rng(701052)
    boot = np.zeros((10000,len(names)))
    rates = np.zeros((2,len(names)))
    for j in range(4):
        g = np.flatnonzero(fam==j)
        assert len(g)==ref['counts'][j]
        rates += pref[g].mean(0)/4
        delta = pref[:,0]-pref[:,1]
        boot += delta[rng.choice(g,(10000,len(g)))].mean(1)/4
    d = rates[0]-rates[1]
    result = {}
    for m,name in enumerate(names):
        ci = np.quantile(boot[:,m]-boot[:,0],[.025,.975])
        result[name] = dict(wins=(diff[:,:,m]>0).sum(0).tolist(),ties=(diff[:,:,m]==0).sum(0).tolist(),
                            rates=rates[:,m].tolist(),interaction=[float(d[m]-d[0]),*ci.tolist()])
    print(json.dumps(result,allow_nan=False,indent=2))


if __name__=='__main__' and __debug__:
    main()
