"""IE measurement-only factorial study. No model inference or image export."""
from ie_free import (np,torch,pattern,fft2,ifft2,rad,Xf,Yf,gaussian_filter,root,PROJECT_ROOT,
                     K,OTF,opt,save,digest,Path,sys,time)
import torch.nn.functional as F
pi=np.pi
def gpu(a):
    return torch.as_tensor(a,device='cuda',dtype=torch.float64)

def scene(stream,b,i):
    g=np.random.default_rng([stream,b,i])
    v=g.normal(size=(256,256))
    if b<2:
        v=gaussian_filter(v,1.25,mode='wrap')
        v=np.tanh(v/v.std())
        if b==0:
            v=ifft2(fft2(v)*(rad<.19)).real
    elif b==2:
        v=gaussian_filter(v,(.85,4.),mode='wrap')
        v=np.tanh(v/v.std())
    else:
        v=gaussian_filter((v>2.65).astype(float),1.1,mode='wrap')
        v=v-v.mean()
    base=.5+.29*v/abs(v).max()
    h=pattern(i%3,g.uniform(0,2*pi),g)
    y,x=g.uniform(-64,64,2)
    h=ifft2(fft2(h)*np.exp(-2j*pi*(y*Yf+x*Xf))).real
    h*=g.choice([-1,1])*[.08,.17][i%2]/abs(h).max()
    return base,h,g.uniform(0,2*pi,3),[y,x]

def prepare():
    global arg,otf,mask,coeff
    y,x=np.indices((256,256))
    arg=gpu(np.stack([2*pi*(ky*y+kx*x) for ky,kx in K]))[:,None]+gpu(np.arange(3)*2*pi/3)[None,:,None,None]
    otf=gpu(OTF)
    f=np.fft.fftfreq(128)/2
    r=np.hypot(f[:,None],f)
    u=np.stack([np.hypot(f[:,None]-ky,f-kx) for ky,kx in K])
    mask=gpu((r<=.21)&(u>=.211)&(u<=.321))
    coeff=torch.exp(-1j*gpu(np.arange(3)*2*pi/3))[None,None,:,None,None]/3

def forward(obj,ph,m):
    illum=1+m*torch.cos(arg+ph[:,:,None,None,None])
    raw=torch.fft.ifft2(torch.fft.fft2(obj[:,None,None]*illum)*otf).real.clamp_min_(0)
    return raw.reshape(-1,3,3,128,2,128,2).mean((4,6))

def ac(z):
    a=(z*coeff).sum(2)
    return torch.fft.ifft2(torch.fft.fft2(a)*mask)

def avg(v,k):
    return F.avg_pool2d(F.pad(v[:,None],(k//2,)*4,mode='circular'),k,1)[:,0]

def detector(z):
    # z already pedestal-subtracted, [scene,direction,phase,y,x]
    a=ac(z)
    e=a.abs().square().sum(1)
    s=avg(e,7)
    crop=lambda x:x[...,16:112,16:112]
    values=crop(torch.stack([s,s/avg(z.mean((1,2)),15).clamp_min(.01),
            s/crop(s).mean((1,2),keepdim=True).clamp_min(1e-20),
            s/avg(e,31).clamp_min(1e-20)],1)).flatten(2)
    peak,idx=values.max(-1)
    return a,torch.stack([peak,(idx//96-48)*2+.5,(idx%96-48)*2+.5],-1)

def block(stream,b,i,n,cal):
    base,h,ph,xy=map(np.array,zip(*(scene(stream,b,j) for j in range(i,i+n))))
    assert (base+h).min()>0 and (base+h).max()<1
    obj=gpu(base if cal else np.concatenate([base,base+h]))
    phase=gpu(ph if cal else np.tile(ph,(2,1)))
    rng=torch.Generator(device='cuda').manual_seed(stream*100000+b*1000+i)
    rows=[]
    for m in ([.4,.8] if cal else [0.,.4,.8]):
        clean=forward(obj,phase,m)
        if not i:
            ref=opt.forward_sim_stack(base[0],OTF,ph[0],modulation=m)[1]
            assert abs(clean[0].cpu().numpy()+.04-ref).max()<1e-10
        dc=0 if cal else float((clean[n:]-clean[:n]).mean(2).abs().max())
        assert dc<1e-10
        if not cal and not m:
            assert (clean[n:]-clean[:n]).abs().max()<1e-10
        exact=ac(clean)
        power=lambda a:a.abs().square().sum(1).mean((1,2))
        for photons in [450,900]:
            z=torch.poisson(clean*photons,generator=rng)/photons
            a,peaks=detector(z)
            sig=power(exact[n:]-exact[:n]) if not cal else torch.zeros_like(power(exact))
            powers=torch.stack([power(exact[:n]),power(a[:n]-exact[:n]),sig,power(a[:n])],1).tolist()
            peaks=peaks.tolist()
            for j in range(n):
                rows.append(dict(bg=b,i=i+j,m=m,p=photons,dcmax=dc,power=powers[j],
                                neg=peaks[j],pos=None if cal else peaks[n+j],xy=None if cal else xy[j].tolist()))
    return rows

@torch.inference_mode()
def main(tag):
    assert tag.isalnum() and tag.startswith('context')
    t=time.time()
    prepare()
    p=root/tag
    p.mkdir(exist_ok=False)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2026-12-31_IE_ten_day_plan.md'),
         names=['raw','intensity','global','local'],K=K.tolist(),batch=16,torch=torch.__version__,gpu=torch.cuda.get_device_name()))
    cal=[r for b in range(2) for i in range(0,128,16) for r in block(76201,b,i,16,True)]
    assert len(cal)==1024
    save(p/'cal.json',cal)
    cuts=np.sort(np.array([r['neg'] for r in cal])[:,:,0],0)[-102]
    save(p/'lock.json',dict(cal=digest(p/'cal.json'),cuts=cuts.tolist()))
    lock=digest(p/'lock.json')
    print('locked',cuts,flush=True)
    for b in range(4):
        assert digest(p/'lock.json')==lock
        rows=[r for i in range(0,128,16) for r in block(76202+b,b,i,16,False)]
        assert len(rows)==768
        save(p/f'test{b}.json',rows)
        print(b,round(time.time()-t,2),flush=True)
    save(p/'complete.json',dict(seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),lock=lock,
         files=[digest(p/f'test{b}.json') for b in range(4)]))
if __name__=='__main__':
    main(sys.argv[1])
