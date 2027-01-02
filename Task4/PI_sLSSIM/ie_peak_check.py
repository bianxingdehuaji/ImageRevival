"""Post hoc search diagnostics on stored coordinates. No images or models."""
from pathlib import Path
import json,sys,numpy as np
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
rows=[r for file in sorted(p.glob('b2_*.json')) for r in json.loads(file.read_text())]
summary=json.loads((p/'summary.json').read_text())['results']
pts=np.array([([v[:2] for v in r['meta']['points']]+[[999,999]])[:2] for r in rows])
out={}
for n,q in summary.items():
    z=np.array([r['results'][n]['peaks'][2] for r in rows])
    d=np.linalg.norm(z[:,None,None,1:3]-pts[None],axis=-1).min(-1)
    det=z[:,0]>q['white']['10']['th']
    match=d<=10
    # Exact expectation under random permutations of locations within each design cell.
    group=np.array([(i%12)+12*int(i//12%4==3) for i in range(len(z))])
    mask=group[:,None]==group[None]
    null=(match*mask).sum(1)/mask.sum(1)
    stats=dict(hits=[q['white'][k]['hit'] for k in ['5','10','20']],det=int(det.sum()),
       near=int(match.trace()),edge=int((abs(z[:,1:3]).max(1)>=80).sum()),
       expected=float(null.sum()),expected_threshold=float(null[det].sum()),
       fp=q['white']['10']['fp'],strong=q['white']['10']['strong'],texturefp=q['white']['10']['texture_fp'])
    assert int(match.diagonal()@det.astype(int))==stats['hits'][1]
    print(n,*stats.values())
    out[n]=stats
if (p/'peaks_check.json').exists():
    assert json.loads((p/'peaks_check.json').read_text())==out
blanks=[r for file in sorted(p.glob('b1_*.json')) for r in json.loads(file.read_text())]
for n in summary:
    neg=np.array([r['results'][n]['peaks'][2][0] for r in blanks])
    z=np.array([r['results'][n]['peaks'][2] for r in rows])
    near=np.linalg.norm(z[:,None,1:3]-pts,axis=-1).min(1)<=10
    hits=[int(((z[b::2,0]>np.sort(neg[b::2])[-5])&near[b::2]).sum()) for b in [0,1]]
    print(n,hits)
    out[n]['within_bg_4fp']=hits
f=p/'bg_check.json'
if f.exists():
    assert out==json.loads(f.read_text())
elif '--archive' in sys.argv:
    with f.open('x') as h:
        json.dump(out,h,allow_nan=False)
