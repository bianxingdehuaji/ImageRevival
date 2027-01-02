"""Post-hoc negative controls: are peaks over real background texture? CPU only."""
from pathlib import Path
import sys,json,numpy as np
import ie_hold as h
from scipy.ndimage import uniform_filter
from scipy.stats import rankdata
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text(encoding='utf8'))
names=read('summary')['names']
out={}
for bg in range(4):
    rows=[r for i in range(0,256,8) for r in read(f'{bg}_{i}')]
    vals=np.array([r['v'][0] for r in rows])
    y,x=vals[:,:,1:3].astype(int).transpose(2,0,1)+96
    q=np.array([r['v'] for r in rows[:32]])
    def compare(k):
        a=q[:,None,0,:,1:3]
        b=q[None,:,k,:,1:3]
        d=np.linalg.norm(a-b,axis=-1)<=10
        m=d[np.arange(32),np.arange(32)]
        return dict(same=m.sum(0).tolist(),wrong=((d.sum((0,1))-m.sum(0))/31).tolist())
    energy=[]
    for r in rows:
        base,_,_,xy=h.s.scene(77002+bg,bg,9000+r['i'])
        assert list(xy)==r['xy']
        v=np.fft.ifft2(np.fft.fft2(base)*h.band).real
        z=uniform_filter(v**2,13,mode='wrap')[32:224,32:224]
        assert z.mean()>0 and z.min()>-1e-12
        energy.append(z/z.mean())
    energy=np.stack(energy)
    perc=rankdata(energy.reshape(256,-1),axis=1).reshape(energy.shape)/192**2
    def score(t):
        a=t[np.arange(256)[:,None],y,x]
        u=(t.sum(0)[y,x]-a)/255
        return dict(same=a.mean(0).tolist(),other=u.mean(0).tolist(),median=np.median(a,0).tolist(),top=(a>.95).sum(0).tolist())
    out[bg]=dict(repeat=compare(4),clean=compare(2),energy=score(energy),percentile=score(perc))
    ix=[0,2,4,5,6,7,10,12,13,14,15]
    print(bg,'percentile',np.round(np.array(out[bg]['percentile']['same'])[ix],3),'repeat',np.array(out[bg]['repeat']['same'])[ix],flush=True)
if '--archive' in sys.argv:
    with (p/'background.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=1,allow_nan=False)
