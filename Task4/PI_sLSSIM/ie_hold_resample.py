"""Post hoc threshold sensitivity. Resample each scenario as one cluster."""
from pathlib import Path
import json,sys,numpy as np
root=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p=root/'contexthold01'
q=root/'contextholdmatch01'
def read(f):
    return json.loads(f.read_text())
old=[r for b in range(4) for r in read(p/f'test{b}.json')]
eq=[r for b in range(4) for r in read(q/f'equal{b}.json')]
assert all(x[:4]==y[:4] for x,y in zip(old,eq,strict=True))
neg=np.array([r[6][0] for r in old])[:,:2,0]
pos=np.array([r[6] for r in eq])[:,:,:2,:]
yx=np.array([r[3] for r in old])
dist=np.linalg.norm(pos[:,:,:,1:]-yx[:,None,None,:],axis=3)
scores=np.where(dist<=10,pos[:,:,:,0],-np.inf)
null=np.array(read(p/'cal.json'))[:,:2,0]
rng=np.random.default_rng(77121)
out=[]
for _ in range(100):
    idx=(rng.integers(192,size=(50,16,192))+np.arange(16)[None,:,None]*192)
    cal=(rng.integers(128,size=(50,8,128))+np.arange(8)[None,:,None]*128).reshape(50,-1)
    locked=np.partition(null[cal],-51,axis=1)[:,-51,None,None,None,:]
    post=np.partition(neg[idx],-10,axis=2)[:,:,-10,None,None,:]
    v=scores[idx]
    tmp=[]
    for t in [locked,post]:
        h=(v>t).mean((1,2))
        diff=h[:,:,1]-h[:,:,0]
        tmp.append(np.column_stack([diff,diff[:,1]-diff[:,0]]))
    out.append(np.stack(tmp,axis=1))
out=np.concatenate(out)
res=dict(quantile=np.quantile(out,[.025,.5,.975],axis=0).tolist(),reverse=((out[:,:,0]>0)&(out[:,:,1]<0)).mean(0).tolist())
print(res)
f=q/'uncertainty.json'
if f.exists():
    assert res==read(f)
elif '--archive' in sys.argv:
    with f.open('x') as g:
        json.dump(res,g,allow_nan=False)

