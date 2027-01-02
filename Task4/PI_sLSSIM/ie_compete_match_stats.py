"""Read-only matching check, paired percentile intervals."""
from pathlib import Path
import sys,sqlite3,json,hashlib
import numpy as np
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text(encoding='utf8'))
pr=read('protocol')
for f,k in [('ie_compete_match.py','code'),('ie_compete.py','parent')]:
    assert hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()==pr[k]
db=sqlite3.connect((p/'eval.db').resolve().as_uri()+'?mode=ro',uri=True)
assert dict(db.execute('select run_id,count(*) from sim_metrics group by run_id'))=={i:192 for i in read('complete')['ids'].values()}
db.close()
r=[x for b in range(4) for x in read(f'bg{b}')]
assert [x['i'] for x in r]==list(range(16,24))*4 and len(set(x['sha'] for x in r))==32
d=np.array([x['matched'] for x in r])
a=np.array([x['scale'] for x in r])
out=dict(err=float(abs(d/d[:,:1]-1).max()),scale=np.quantile(a,[0,.5,1],axis=0).tolist())
print(out)
ix=(np.arange(4)[None,:,None]*8+np.random.default_rng(77703).integers(8,size=(10000,4,8))).reshape(10000,32)
for rid in ('138','173'):
    t=np.array([x['runs'][rid] for x in r])
    out[rid]={}
    for label,z in [('absolute',t),('gain',t/a)]:
        delta=z[:,1]-z[:,2]
        v=dict(avg=z.mean(0).tolist(),mean=float(delta.mean()),neg=int(sum(delta<0)),ci=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
        out[rid][label]=v
        print(rid,label,v)
if '--archive' in sys.argv:
    with (p/'summary.json').open('x',encoding='utf8') as f:json.dump(out,f,allow_nan=False,indent=1)
