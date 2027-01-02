"""Post hoc scale and omission specificity checks, no new fields or predictors."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
p = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/contextj2test01'


def fields(t):
    return [v for b in range(4) for j in range(0,128 if t else 64,8)
            for v in json.loads((p/f'{t}_{b}_{j}.json').read_bytes())]


def auc(z):
    n = len(z)
    return float((rankdata(np.r_[z[:,0],z[:,1]])[n:].mean()-(n+1)/2)/n)


def main():
    c,x = fields(0),fields(1)
    s = np.array([v['score'] for v in x])
    r = np.array([v['rank'] for v in x])[:,:,0:2]<1638
    result = {}
    for variant in ('original','peak_rescaled'):
        def adjusted(rows):
            return np.array([np.array(v['score'])*((.08,.17)[v['i']%2] if variant!='original' else 1) for v in rows])
        cut = np.sort(adjusted(c).ravel())[-12]
        z = adjusted(x)
        miss = z[:,1]<=cut
        row = dict(cut=float(cut),auc=auc(z),miss=int(miss.sum()),fp=int((z[:,0]>cut).sum()),
                   covered=r[miss,1].sum(0).tolist(),detected=r[~miss,1].sum(0).tolist(),strata=[])
        for g in [np.arange(512)%2==j for j in range(2)]+[np.arange(512)//2%4==j for j in range(4)]:
            row['strata'].append(dict(auc=auc(z[g]),miss=int(miss[g].sum()),
                                      fp=int((z[g,0]>cut).sum()),neg_sd=float(z[g,0].std(ddof=1)),
                                      gap=float((z[g,1]-z[g,0]).mean())))
        result[variant]=row
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
