"""Phase 0. Read archived JSON and MRC dimensions only. No model imports."""
from pathlib import Path
import struct
import json,collections,statistics as st
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/Path('output/Task4/PI_sLSSIM/archive_records/c46_49_pilot/real')
rows=[json.loads(f.read_bytes()) for f in sorted(p.glob('*.json'))]
s=['classic','triad','hifi']
assert len(rows)==len({r['file'] for r in rows})==76
for split in ['C20','BioSR_MT','CCPs','Lysosomes']:
    a=[r for r in rows if r['split']==split]
    assert len(a)==dict(C20=44,BioSR_MT=8,CCPs=12,Lysosomes=12)[split]
    assert all(max(s,key=lambda k:st.mean(r['projection'][k]))==r['choice'] for r in a)
    print(split,collections.Counter(r['choice'] for r in a))
    # model, fixed winner, choice minus HiFi, choice minus best, oracle minus best, hits
    for m in ['Two','Aniso','Full_MW','MW_no_hf']:
        assert all(len(r['scores'][k][m])==3 for r in a for k in s)
        v=[{k:st.mean(z[0] for z in r['scores'][k][m]) for k in s} for r in a]
        best=max(s,key=lambda k:st.mean(x[k] for x in v))
        gaps=[st.mean(x[r['choice']]-x[k] for x,r in zip(v,a)) for k in ['hifi',best]]
        print(m,best,*(round(t,6) for t in gaps+[st.mean(max(x.values())-x[best] for x in v)]),sum(x[r['choice']]==max(x.values()) for x,r in zip(v,a)))

data=json.loads((p.parent/'synthetic_check.json').read_bytes())['records']
for vis in [0,1]:
    for photons in [0,300,900]:
        g=[r['scores'] for r in data if r['visible']==vis and r['photons']==photons]
        assert len(g)==36
        print(vis,photons,[sum(z[0][j]>max(y[j] for y in z[1:]) for z in g) for j in [0,1]])

base=PROJECT_ROOT/'datasets/Task4/BioSR_All'
for key in ['RawSIMData','RawGTSIMData','GTSIM']:
    counts=collections.Counter()
    for f in base.rglob(key+'_level_*.mrc'):
        with f.open('rb') as fd:
            counts[struct.unpack('<3i',fd.read(12))]+=1
    print(key,counts)
