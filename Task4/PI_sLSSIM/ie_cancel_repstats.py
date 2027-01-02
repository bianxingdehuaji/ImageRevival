"""Power with/without channel cross terms, pooled over scenes."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text(encoding='utf8'))
assert read('protocol')['code']==hashlib.sha256(Path(__file__).with_name('ie_cancel_repeat.py').read_bytes()).hexdigest()
assert len(read('complete')['ids'])==2
data=[r for b in range(4) for i in (0,8) for r in read(f'{b}_{i}')]
ix=(np.arange(4)[None,:,None]*16+np.random.default_rng(77304).integers(16,size=(10000,4,16))).reshape(10000,64)
result={}
for n in ['138','173']:
    a=np.array([r[n] for r in data])
    def power(u,v):
        return np.stack([u.sum(1)*v.sum(1),(u*v).sum(1)],1)
    d,b,c=(a[:,1::2]-a[:,::2]).transpose(1,0,2)
    u,v=((a[:,2:4]-a[:,4:])/np.sqrt(2)).transpose(1,0,2)
    noise=(power(u,u)+power(v,v))/2
    powers=np.stack([power(d,d),power(u,u),power(v,v),noise,power(b,c)],1)
    estimates=powers.mean(0)
    boot=powers[ix].mean(1)
    r=estimates[:,0]/estimates[:,1]
    br=boot[:,:,0]/boot[:,:,1]
    def ci(x):return np.quantile(x,[.025,.975],axis=0).tolist()
    result[n]=dict(power=estimates.tolist(),powerCI=ci(boot),ratio=r.tolist(),ratioCI=ci(br),
        gap=float(r[0]-r[3]),gapCI=ci(br[:,0]-br[:,3]),nonpositive=int((boot[:,4,1]<=0).sum()),
        crossCI=ci(boot[:,:,0]-boot[:,:,1]),absSigned=[float(abs(d.sum(1)).mean()),float(d.sum(1).mean())])
    print(n,np.round(estimates,6),np.round(r,4),np.round(ci(br),4),np.round(ci(br[:,0]-br[:,3]),4),result[n]['nonpositive'])
if '--archive' in sys.argv:
    with (p/'summary.json').open('x',encoding='utf8') as f:json.dump(result,f,allow_nan=False,indent=1)
