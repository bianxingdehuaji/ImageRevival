"""Exploratory two-sample bootstrap, resampling calibration and paired evaluation scenes."""
from pathlib import Path
import sys,json
import numpy as np
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text(encoding='utf8'))
def scenes(t,n):return [x for b in range(4) for j in range(0,n,8) for x in read(f'{t}_{b}_{j}')]
cal=np.array([x['peaks'][0] for x in scenes(0,64)])[:,:,0]
rows=scenes(1,96)
peaks=np.array([x['peaks'] for x in rows])
xy=np.array([x['xy'] for x in rows])
loc=np.linalg.norm(peaks[:,1,:,1:]-xy[:,None],axis=-1)<=10
rng=np.random.default_rng(77305)
def resample(n):return (np.arange(4)[None,:,None]*n+rng.integers(n,size=(100,4,n))).reshape(100,-1)
def score(ix,c):
    fp=(peaks[ix,0,:,0]>c).mean(1)
    hit=((peaks[ix,1,:,0]>c)&loc[ix]).mean(1)
    return np.stack([fp,hit,fp-fp[:,:1],hit-hit[:,:1]],2)
fixed=score(np.arange(384)[None,:],np.array(read('cuts')))[0]
samples=[]
for _ in range(100):
    c=np.partition(cal[resample(64)],-12,axis=1)[:,[-12],:]
    samples.append(score(resample(96),c))
bounds=np.quantile(np.concatenate(samples),[.0125,.9875],axis=0)
out={}
for j,n in enumerate(read('protocol')['names']):
    out[n]=dict(point=fixed[j].tolist(),interval=bounds[:,j].tolist())
    print(n,np.round(fixed[j],3),np.round(bounds[:,j,3],3))
if '--archive' in sys.argv:
    with (p/'uncertainty.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=1)
