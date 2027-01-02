"""Read-only recomputation from scalar records."""
import json
import hashlib
from pathlib import Path
from itertools import product
from statistics import median

PROJECT_ROOT = Path(__file__).resolve().parents[2]
folder = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/order01'


def load(name):
    return json.loads((folder/(name+'.json')).read_text(encoding='utf8'))


lock = load('lock')
assert hashlib.sha256(Path(__file__).with_name('ie_order01.py').read_bytes()).hexdigest()==lock['code']
ref = load('reference')['scores']
for name in ['widefield','138']+(['141','142'] if load('stop')=='C' else []):
    obj = load(name)
    data = obj['scores']
    vals = [[x[4] for x in field] for field in data.values()]
    drift = median(y-x for x,y in vals)
    print(name,'ranges',[max(q)-min(q) for q in zip(*vals)],'median shift',drift)
    keep = []
    for row in obj['pairs']:
        i,j = str(row['i']),str(row['j'])
        margins = []
        for a,b in product(range(9),repeat=2):
            u,v = [x[a] for x in ref[i]]
            s,t = [x[b] for x in ref[j]]
            e = abs(u-v)+abs(s-t)
            x,y = [q[a] for q in data[i]]
            z,w = [q[b] for q in data[j]]
            margins.append([min(u-s,v-t)-e,min(x-z,y-w,w-x)-e,min(x-z,y-w,z-y)-e])
        assert list(map(min,zip(*margins)))==[row['gate'],*row['robust']]
        if row['gate']>0:
            keep.append(row)
    print('positive', [sum(r['D'][k]>0 for r in keep) for k in (0,1)],
          'retention',[median(r['retention'][k] for r in keep) for k in (0,1)])
    for key in ['R','robust']:
        best = max(keep,key=lambda r:max(r[key]))
        print(key,best['i'],best['j'],max(best[key]),sum(max(r[key])>0 for r in keep))
        print('LOO',[round(max(max(r[key]) for r in keep if i not in (r['i'],r['j'])),6) for i in range(44,52)])
    for r in keep:
        if max(r['R'])>0 or r==best:
            print(r)
