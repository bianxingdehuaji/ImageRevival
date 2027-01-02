"""ArgoSIM single-ROI response control. Summaries only, no image stored."""
from pathlib import Path
import numpy as np,json,hashlib,sys
from v21b_argosim_fetch_check import decode_zarr_array
from scipy.ndimage import rotate,uniform_filter,zoom
from scipy.fft import fft2,ifft2
base=Path(__file__).resolve().parents[2]
root=base/'output/Task4/PI_sLSSIM/archive_records'
src=root/'v2_1_phase2_builder_b/argosim_eval/protocol.json'
ref=json.loads(src.read_text())
prev=json.loads((root/'innovation_ie/probeargo01/protocol.json').read_text())
z=next((base/'datasets/Task4/external_v21b/argosim').rglob('465nm_sim_results.zarr'))
raw=decode_zarr_array(z/'imgs_raw').reshape(3,3,950,950)
phot=np.maximum((raw-decode_zarr_array(z/'offset'))/decode_zarr_array(z/'gain'),0).astype('f')
r=phot[:,:,224:726,224:726]
assert hashlib.sha256((r/r.max()*65535).astype('f').tobytes()).hexdigest()==prev['raw']
angle=ref['wf_locked_rot_angle_deg']
bars=np.array(ref['wf_locked_bar_centers_px'])
gaps=(bars[1:]+bars[:-1])//2
n=1004
y,x=np.indices((n,n))
f=np.fft.fftfreq(n)
radius=np.hypot(f[:,None],f)
cut=2*1.3/.509*.0325
scale=cut/.21
rho=np.minimum(radius/cut,1)
otf=2/np.pi*(np.arccos(rho)-rho*np.sqrt(1-rho**2))
box=(1+np.exp(-2j*np.pi*f))/2
transfer=box[:,None]*box*otf
band=(radius>=.211*scale)&(radius<=.321*scale)
dc=r.mean((0,1),dtype=float)
bright=zoom(uniform_filter(dc,9),2,grid_mode=True,order=1,mode='nearest')
ac=np.fft.fft(r.astype(float),axis=1)[:,1]/3
def reduce(v):
    u=rotate(v,angle,order=1,reshape=False)[382:622]
    means=np.array([[row[:,i-8:i+9].mean() for i in np.r_[bars,gaps]] for row in np.split(u,2)])
    st=means.mean(0)
    ratio=st[:10]/np.r_[st[10],(st[10:-1]+st[11:])/2,st[-1]]
    return dict(response=means.tolist(),median_ratio=float(np.median(ratio)),wins=int(sum(ratio>1)),
                halves=np.median(means[:,:10],axis=1).tolist())
def evaluate(k):
    out=np.zeros_like(radius)
    coherence=[]
    for (ky,kx),v in zip(k,ac):
        ph=np.exp(-2j*np.pi*(ky*y+kx*x))
        u=v*ph[::2,::2]*np.exp(-1j*np.pi*(kx+ky))
        coherence.append(float(abs(u.sum())/abs(u).sum()))
        support=np.hypot(f[:,None]-ky,f-kx)
        spec=np.tile(fft2(v),(2,2))*transfer*((support>=.211*scale)&(support<=.321*scale))
        out+=(ifft2(spec)*ph*np.exp(-1j*np.angle(u.mean()))).real
    t=fft2(out)*band
    ps=uniform_filter(abs(t)**2,35,mode='wrap')/np.maximum(.001,uniform_filter(band.astype(float),35,mode='wrap'))
    white=ifft2(t/np.sqrt(np.maximum(ps,ps.mean()*1e-5))).real
    return dict(phase_coherence=coherence,raw=reduce(out*out),white=reduce(white**2),
            scaled=reduce(white**2/np.maximum(bright,.01)),constant=reduce(white**2/dc.mean()))
data=dict(input=prev['raw'],code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    source=hashlib.sha256(src.read_bytes()).hexdigest(),cutoff=cut,wf=reduce(bright))
for key,k in ref['carriers_cyc_per_hr_px'].items():
    data[key]=evaluate(np.array(k))
data['reverse']=evaluate(-np.array(ref['carriers_cyc_per_hr_px']['author']))
print('widefield',data['wf']['median_ratio'])
for k in ['classic','local','author','reverse']:
    d=data[k]
    print(k,np.round(d['phase_coherence'],4),[(m,round(d[m]['median_ratio'],3),d[m]['wins']) for m in ('raw','white','scaled','constant')])
p=root/'innovation_ie/contextslide01'
if (p/'slide.json').exists():
    assert data==json.loads((p/'slide.json').read_text())
elif '--archive' in sys.argv:
    p.mkdir(exist_ok=False)
    with (p/'slide.json').open('x') as h:
        json.dump(data,h,allow_nan=False)
