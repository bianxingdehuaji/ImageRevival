"""Post-hoc curvature and overlap checks. Reads existing summaries only."""
from pathlib import Path
import numpy as np,json,sys
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(k):return json.loads((p/(k+'.json')).read_text())
rows=[read('b'+str(i)) for i in range(16)]
rng=np.random.default_rng(77910)
ix=np.stack([rng.choice(np.where(np.arange(16)//2%4==b)[0],(10000,4)) for b in range(4)],1).reshape(10000,16)
res={}
for rid in ['138','173']:
    q=np.array([[r['runs'][rid]['gain'] for r in z] for z in rows])
    d=q[:,:,:,0]-q[:,:,:,1]
    u=d[:,:2,:].mean(1)
    z=np.stack([u[:,4]-.5*(u[:,0]+u[:,3]),u[:,1]-u[:,0],u[:,3]-u[:,2],
              d[:,0,1]-d[:,1,1],d[:,0,1]-d[:,2,1],d[:,2,1]-d[:,1,1]],1)
    res[rid]=dict(mean=z.mean(0).tolist(),ci=np.quantile(z[ix].mean(1),[.025,.975],axis=0).tolist())
    print(rid,np.round(z.mean(0),5),np.round(res[rid]['ci'],5))
if '--archive' in sys.argv:
    with (p/'curvature.json').open('x',encoding='utf8') as f:json.dump(res,f,indent=1)
