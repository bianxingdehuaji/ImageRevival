"""D8: carrier sensitivity at identical exposures, no network calls."""
import ie_hold as h
from ie_hold import e,s,torch,np,Path,time,save,root,sys,digest,json,PROJECT_ROOT
def estimate(z):
    a=(z*e.coeff).sum(2)
    centre=torch.round(e.gpu(e.K)*256)
    f=e.gpu(np.fft.fftfreq(128)*128)
    box=(f[:,None]-centre[:,0,None,None]).abs().maximum((f-centre[:,1,None,None]).abs())<=3
    j=(torch.fft.fft2(a).abs()*box).flatten(2).argmax(2)
    k=torch.stack([f[j//128],f[j%128]],2)
    x=e.gpu(np.arange(128))/128
    for step in [.1,.01]:
        freq=k[:,:,:,None]+step*e.gpu(np.arange(-5,6))
        mat=torch.exp(-2j*np.pi*freq[...,None]*x)
        amp=(mat[:,:,0]@a@mat[:,:,1].transpose(-2,-1)).abs()
        j=amp.flatten(2).argmax(2)
        k+=step*(torch.stack([j//11,j%11],2)-5)
    return k/256

def reconstruct(z,k):
    f=e.gpu(np.fft.fftfreq(128)/2)
    y,x=k[...,0,None,None],k[...,1,None,None]
    u=torch.hypot(f[:,None]-y,f-x)
    mask=(torch.hypot(f[:,None],f)<=.21)&(u>=.211)&(u<=.321)
    g=e.gpu(np.arange(256))
    car=torch.exp(-2j*np.pi*(y*g[:,None]+x*g))
    ac=(z*e.coeff).sum(2)
    p=(ac*car[...,::2,::2]).mean((-2,-1),keepdim=True)*torch.exp(-1j*np.pi*(x+y))
    v=s.fft(ac)*mask*s.weight
    vv=torch.fft.ifftshift(s.F.pad(torch.fft.fftshift(v,dim=(-2,-1)),(64,)*4),dim=(-2,-1))
    return (s.inv(vv)*car*(p.conj()/p.abs().clamp_min(1e-14))).real.sum(1).float()

def turn(k,d):
    a=2*torch.asin(d/(512*torch.linalg.norm(k,dim=-1,keepdim=True)))
    return k*a.cos()+torch.stack([-k[...,1],k[...,0]],-1)*a.sin()

@torch.inference_mode()
def main(tag):
    t=time.time()
    h.init()
    assert tag.isalnum() and tag.startswith('context')
    parent=root/'contexthold01'
    p=root/tag
    p.mkdir(exist_ok=False)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),parent=digest(parent/'lock.json'),modes=['true','half','one','estimated']))
    k=e.gpu(e.K)[None]
    for b in range(4):
        rows=[]
        for c in range(4):
            for i in range(0,48,8):
                z,xy,d=h.block(b,c,i)
                est=estimate(z)
                dc=s.intensity(z)
                peaks=[]
                for key in [k,turn(k,.5),turn(k,1),est]:
                    img=reconstruct(z,key)
                    if key is k:
                        assert torch.allclose(img,s.physical(z),atol=1e-7)
                    peaks.append(torch.cat([h.observe(v,w) for v,w in zip(img.chunk(3),dc.chunk(3))]))
                val=torch.stack(peaks,1).cpu().numpy()
                err=torch.linalg.norm(est-k,dim=-1).cpu().numpy()*256
                for j in range(8):
                    rows.append([b,c,i+j,xy[j].tolist(),h.fingerprint(z[j::8]),err[j::8].tolist(),val[j::8].tolist()])
        save(p/f'k{b}.json',rows)
        print(b,round(time.time()-t,1),flush=True)
    stress=[x for b in range(4) for i in range(0,192,8) for x in h.run(b,3,i,True)]
    save(p/'stress.json',stress)
    save(p/'complete.json',dict(seconds=time.time()-t,files=[digest(p/f'k{b}.json') for b in range(4)],stress=digest(p/'stress.json')))
if __name__=='__main__':
    main(sys.argv[1])
