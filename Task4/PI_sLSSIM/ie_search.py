"""Frozen, single-stack physical localization. No fitted parameters."""
from ie_bg_transfer import scene,e,detector,torch,sys,Path,np,root,time,save,digest,PROJECT_ROOT
from ie_free import X,Y,band,rad
import torch.nn.functional as F
import hashlib,json
fft=torch.fft.fft2
inv=torch.fft.ifft2

def prep():
    global bank,support,prior,car,lr_car,weight
    e.prepare()
    angles=np.arange(16)*np.pi/16
    atoms=[]
    for a in angles:
        u=X*np.cos(a)+Y*np.sin(a)
        envelope=np.exp(-(X*X+Y*Y)/(2*8**2))
        atoms.append(envelope*np.exp(2j*np.pi*(.26*u+.002*u*u)))
    for a in np.arange(12)*np.pi/18:
        v=0
        for t in a+np.arange(3)*2*np.pi/3:
            u=X*np.cos(t)+Y*np.sin(t)
            r=Y*np.cos(t)-X*np.sin(t)
            v+=np.exp(-u*u/1.45-(r-6)**2/56)
        atoms.append(v)
    bank=fft(torch.as_tensor(np.fft.ifftshift(np.stack(atoms),axes=(-2,-1)),device='cuda',dtype=torch.complex64)).conj()
    support=e.gpu(band.astype(float)).float()
    prior=e.avg(support[None],11).clamp_min(.001)
    y,x=np.indices((256,256))
    car=torch.exp(-1j*e.gpu(np.stack([2*np.pi*(ky*y+kx*x) for ky,kx in e.K])))
    lr_car=car[:,::2,::2]
    f=np.fft.fftfreq(128)/2
    ix=np.rint(f*256).astype(int)
    weight=e.gpu(e.OTF[np.ix_(ix,ix)]*np.cos(np.pi*f[:,None])*np.cos(np.pi*f))
    weight=weight*torch.exp(-1j*np.pi*e.gpu(f[:,None]+f))

def physical(z):
    a=(z*e.coeff).sum(2)
    p=(a*lr_car).mean((-2,-1),keepdim=True)
    u=fft(a)*e.mask*weight
    u=torch.fft.ifftshift(F.pad(torch.fft.fftshift(u,dim=(-2,-1)),(64,)*4),dim=(-2,-1))
    return (inv(u)*car*(p.conj()/p.abs().clamp_min(1e-14))).real.sum(1).float()

def intensity(z):
    dc=e.avg(z.mean((1,2)),7).clamp_min(.01)
    return F.interpolate(dc[:,None].float(),scale_factor=2,mode='bilinear',align_corners=False)[:,0].rsqrt()

def observer(x,dc):
    crop=lambda t:t[...,32:224,32:224]
    def maximum(t):
        v,idx=crop(t).flatten(-2).max(-1)
        return torch.stack([v,idx//192-96,idx%192-96],-1)
    t=fft(x)*support
    P=e.avg(t.abs().square(),11)/prior
    floor=P.mean((-2,-1),keepdim=True)*1e-5
    h=inv(t/torch.maximum(P,floor).clamp_min(1e-24).sqrt()).real*dc
    en=e.avg(h.square(),13)
    first=maximum(en/crop(en).mean((-2,-1),keepdim=True).clamp_min(1e-18))
    r=inv(fft(h)[:,None]*support*bank).abs().square()
    r=r/crop(r).mean((-2,-1),keepdim=True).clamp_min(1e-18)
    # real-valued fork has 1 df; use standardized absolute response, not complex magnitude scale
    r[:,:16]*=2
    best=maximum(r.amax(1))
    return torch.stack([first,best],1)

def batch(stream,b,c,i,n,cal):
    # distinct scenes across conditions; adjacent sextets balance families and strengths
    data=[(e.scene if cal else scene)(stream,b,3000*c+j) for j in range(i,i+n)]
    base,h,phase,xy=map(np.array,zip(*data))
    assert (base+h).min()>0 and (base+h).max()<1
    m=[.4,.8,0][c//2]
    photons=[450,900][c%2]
    gt=base if cal else np.concatenate([base,base+h])
    ph=phase if cal else np.tile(phase,(2,1))
    clean=e.forward(e.gpu(gt),e.gpu(ph),m)
    if not cal:
        assert (clean[n:]-clean[:n]).mean(2).abs().max()<1e-10
        if m==0:
            assert (clean[n:]-clean[:n]).abs().max()<1e-10
    rng=torch.Generator(device='cuda').manual_seed(stream*100000+b*10000+c*1000+i)
    z=torch.poisson(clean*photons,generator=rng)/photons
    return z,gt,ph,xy

def measure(z):
    return torch.cat([detector(z)[1][:,3:4],observer(physical(z),intensity(z))],1).cpu().numpy()

def rows(z,xy,val,b,c,i,cal):
    n=len(xy)
    assert np.isfinite(val).all()
    h=[hashlib.sha256(t.tobytes()).hexdigest() for t in z.cpu().numpy()]
    return [dict(b=b,c=c,i=i+j,xy=None if cal else xy[j].tolist(),neg=val[j].tolist(),
             pos=None if cal else val[n+j].tolist(),sha=h[j::n]) for j in range(n)]

def protocol():
    return dict(plan=digest(PROJECT_ROOT/'report/2026-12-31_IE_D56_search.md'),
        scripts={k:digest(Path(__file__).with_name(k+'.py')) for k in ['ie_bg_factor','ie_bg_whiten','ie_bg_transfer','ie_free','ie_search']},
        names=['prior','physical_energy','physical_bank'],torch=torch.__version__,gpu=torch.cuda.get_device_name())

def lock(p,cal):
    save(p/'cal.json',cal)
    cuts=np.sort(np.array([r['neg'] for r in cal])[:,:,0],axis=0)[-int((len(cal)+1)*.10)]
    save(p/'lock.json',dict(cuts=cuts.tolist(),cal=digest(p/'cal.json'),protocol=digest(p/'protocol.json')))
    return digest(p/'lock.json')

@torch.inference_mode()
def main(tag):
    assert tag.startswith('context') and tag.isalnum()
    t=time.time()
    p=root/tag
    p.mkdir(exist_ok=False)
    prep()
    save(p/'protocol.json',dict(**protocol(),stream=76601))
    def run(b,c,cal):
        out=[]
        for i in range(0,128 if cal else 256,8):
            z,gt,ph,xy=batch(76601 if cal else 76602+b,b,c,i,8,cal)
            out+=rows(z,xy,measure(z),b,c,i,cal)
        return out
    sha=lock(p,[x for b in range(2) for c in range(4) for x in run(b,c,True)])
    print('locked',sha,flush=True)
    for b in range(4):
        assert digest(p/'lock.json')==sha
        save(p/f'test{b}.json',[x for c in range(6) for x in run(b,c,False)])
        print(b,round(time.time()-t,1),flush=True)
    save(p/'complete.json',dict(seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),lock=sha,
        files=[digest(p/f'test{b}.json') for b in range(4)]))
if __name__=='__main__':
    main(sys.argv[1])
