"""Inference-only Aniso implementation. CPU local carrier search, CUDA Fourier operations."""
from review_c34_widths import c,np,torch
from scipy.ndimage import gaussian_filter
from functools import lru_cache


def projected(raw):
    stack = c._gentle_equalize_minmax(raw).reshape(3,3,*raw.shape[-2:])
    dc = stack.mean(1)
    ac = (stack*np.exp(-2j*np.pi*np.arange(3)/3)[None,:,None,None]).mean(1)*2
    return dc,ac


def search(dc,ac,full=False):
    """Reproduce the C31 peak, shared annulus fallback and 0.2-bin refinement."""
    _,n,m = dc.shape
    assert n==m and n>=128
    w = np.hanning(n)
    p = (dc-gaussian_filter(dc,(0.,4.,4.)))*ac*np.outer(w,w)
    f = np.fft.fftfreq(n)*.5
    r = np.hypot(f[:,None],f)
    mask = (r>=.085)&(r<=.235)
    if not full:
        mask &= (f[:,None]>0)|((f[:,None]==0)&(f>0))
    spectrum = abs(np.fft.fft2(p))
    sp = np.where(mask,spectrum,0)
    peaks = sp.reshape(3,-1).argmax(1)
    score = sp.reshape(3,-1).max(1)/(np.median(spectrum[:,mask],axis=1)+1e-8)
    ring = mask & (abs(r-r.flat[peaks[score.argmax()]])<=.022)
    ks = []
    for j in range(3):
        peak = np.where(ring,sp[j],0).argmax() if score[j]<4.5 and ring.any() else peaks[j]
        y,x = np.unravel_index(peak,r.shape)
        delta = np.linspace(-4.,4.,41)
        a,b = f[y]*(2*n)+delta,f[x]*(2*n)+delta
        t = np.arange(n,dtype=float)
        surf = abs(np.exp(-2j*np.pi*a[:,None]*t/n) @ p[j] @ np.exp(-2j*np.pi*b[None,:]*t[:,None]/n))
        iy,ix = np.unravel_index(surf.argmax(),surf.shape)
        ks.append([a[iy]/(2*n),b[ix]/(2*n)])
    return np.array(ks)


@lru_cache(maxsize=2)
def constants(n):
    otf = torch.as_tensor(c.build_circular_otf(n,n,cutoff_ratio=.21),device="cuda",dtype=torch.float64)
    f = torch.fft.fftfreq(n,device="cuda",dtype=torch.float64)
    rad = torch.hypot(f[:,None],f)
    return otf,torch.fft.ifft2(otf),(1-rad/(2.05*.21)).clamp(0,1),rad>=.035


def up(x):
    n = x.shape[-1]
    v = torch.as_tensor(x.astype("f"),device="cuda").double()
    pad = n-n//2
    s = torch.fft.fftshift(torch.fft.fft2(v),dim=(-2,-1))
    s = torch.nn.functional.pad(s,(pad,n-pad,pad,n-pad))
    return (torch.fft.ifft2(torch.fft.ifftshift(s,dim=(-2,-1))).real*4).float()


def stretch(v):
    v = v.real.clamp_min(0.)
    return ((v-v.min())/(v.max()-v.min()+1e-8)).float()


@torch.inference_mode()
def aniso(raw,full=False):
    fft,inv = torch.fft.fft2,torch.fft.ifft2
    dc,ac = projected(raw)
    ks = search(dc,ac,full)
    n = 2*dc.shape[-1]
    aligned = c.align_raw_stack_to_size(dc.astype("f"),n,n)
    otf,psf,apo,band = constants(n)
    grid = torch.arange(n,device="cuda",dtype=torch.float64)
    angles,cohs,parts,orient = [],[],[],[]
    num = torch.zeros_like(psf)
    den = torch.zeros_like(otf)
    for j,(ky,kx) in enumerate(ks):
        a,b,d = up(np.stack([dc[j],ac[j].real,ac[j].imag]))
        cp = torch.complex(b,d).to(torch.complex128)*.5
        ramp = torch.exp(-2j*torch.pi*(ky*grid[:,None]+kx*grid))
        op = abs(fft(psf*ramp))
        om = abs(fft(psf*ramp.conj()))
        c0 = fft(a.double())
        use = (otf>.08)&(op>.08)&band
        ref = op*c0*use
        obs = otf*fft(cp*ramp)*use
        cross = (ref.conj()*obs).sum()
        phi = cross.angle()
        cohs.append(abs(cross)/(ref.norm()*obs.norm()).clamp_min(1e-12))
        angles.append(phi)
        cp = inv(fft(cp)*(otf>1e-3))
        z = .35*torch.exp(1j*phi)
        plus = cp*ramp
        acnum = z.conj()*op*fft(plus)+z*om*fft(plus.conj())
        acden = .35**2*(op.square()+om.square())
        dcnum = otf*c0
        num += dcnum
        den += otf.square()
        parts.append((acnum,acden))
        orient.append(stretch(inv(apo*(dcnum+acnum)/(otf.square()+acden+.18**2))))
    coh = torch.stack(cohs)
    weights = coh.clamp_min(.001).square()
    weights = (weights/(weights.mean()+1e-8)).clamp(.15,2.5)
    for j,(u,v) in enumerate(parts):
        num += weights[j]*u
        den += weights[j]*v
    l,m,h = [stretch(inv(apo*num/(den+k*k))) for k in (.50,.16,.04)]
    data = torch.stack([l,m-l,h-m,*orient]).cpu().numpy()
    return np.concatenate([aligned,data]),ks,torch.stack(angles).tolist(),coh.tolist()
