"""CPU self-correlation origin check, no optical rendering."""
import ie_hold as h
from pathlib import Path
import sys,json,numpy as np
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
f=np.fft.fftfreq(256)
stats=[]
for b in range(4):
    for i in range(0,128,8):
        rows=json.loads((p/f'1_{b}_{i}.json').read_text())
        for j,r in enumerate(rows):
            _,_,t,_,xy=h.newscene(b,3,5120+i+j)
            assert list(xy)==r['xy']
            # re-center the known template, test on target alone
            a=np.fft.fft2(t)
            k=a*np.exp(2j*np.pi*(f[:,None]*xy[0]+f[None,:]*xy[1]))
            center=np.fft.ifft2(k)
            assert np.max(abs(center.imag))<1e-9
            unit=np.fft.ifftshift(center.real)
            m=abs(np.fft.ifft2(a*np.fft.fft2(unit).conj()).real)/(t*t).sum()
            y,x=np.rint(xy).astype(int)+128
            peak=np.array(np.unravel_index(np.argmax(m),m.shape))-128
            stats.append([float(np.linalg.norm(peak-xy)),float(m[y,x]),float(m.max())])
d,r,s=np.array(stats).T
out=dict(n=len(d),within10=int(sum(d<=10)),maxDistance=float(d.max()),minNearest=float(r.min()),medianNearest=float(np.median(r)),medianBest=float(np.median(s)))
print(out)
if '--archive' in sys.argv:
    with (p/'origin.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=1)
