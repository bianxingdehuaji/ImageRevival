"""Secondary audit: direct ranks and split false alarms. Does not recalibrate."""
from pathlib import Path
import json,numpy as np
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/probesingle02'
def read(q):
    return json.loads((p/q).read_text())
summary=read('summary.json')
a=[r for f in sorted(p.glob('b?_???.json')) for r in read(f.name)]
ids=read('protocol.json')['ids']
def det(k):
    if k in ['SIM','DC']:
        keys=[k]
    else:
        name,stage=k.split('_')
        keys=[str(i)+'_'+stage for i in ids[name]]
    return np.array([sum(np.asarray(r['det'][key]) for key in keys)/len(keys) for r in a])
bg=np.array([r['meta']['bg'] for r in a])
meta=[r['meta'] for r in a[192:]]
loc=np.array([r['loc'] for r in meta])
family=np.array([r['family'] for r in meta])
for j in range(3):
    bh=[r['bh'] for r in meta if r['family']==j]
    print('Bhattacharyya',j,min(bh),np.median(bh),max(bh))
results={}
hit={}
for key in ['DC','SIM']+[n+'_'+s for n in ids for s in read('protocol.json')['stages']]:
    x=abs(det(key)).reshape(408,9,16)
    v=x.max(1).max(1)
    g=x[192:].max(1).argmax(1)==loc
    q=summary['methods'][key]
    fixed=v[96:192]>q['locked']['th']
    fixed_by_bg=[int(sum(fixed[bg[96:192]==j])) for j in [0,1]]
    assert sum(fixed_by_bg)==q['locked']['fp']
    # Fewer than 10 null scores >= the candidate and the argmax cell is correct.
    u=((v[96:192,None]>=v[None,192:]).sum(0)<10)&g
    assert u.sum()==q['10']['loc']
    hit[key]=u
    null=v[96:192]>q['10']['th']
    roc_by_bg=[int(sum(null[bg[96:192]==j])) for j in [0,1]]
    results[key]=dict(fp_locked=fixed_by_bg,fp_roc=roc_by_bg,
        correct_by_bg_family=[[int(sum(u&(bg[192:]==b)&(family==j))) for j in range(3)] for b in range(2)])
    print(key,fixed_by_bg,roc_by_bg,results[key]['correct_by_bg_family'])
for n in ids:
    for k in ['out9','front9','native','input3','SIM']:
        l=hit[n+'_rg5']
        r=hit[k if k=='SIM' else n+'_'+k]
        print(n,k,'unique hits',sum(l&~r),sum(r&~l))
if (p/'background.json').exists():
    assert read('background.json')==results
else:
    import sys
    if '--archive' in sys.argv:
        with (p/'background.json').open('x') as f:
            json.dump(results,f)
