"""D7. Locked single-stack observers, novel morphology, no fitting."""
import ie_search as s
from ie_search_origin import prepare
from ie_search import e,torch,sys,np,Path,root,digest,save,time,PROJECT_ROOT,json,hashlib,X,Y,band
from ie_free import fft2,ifft2,Xf,Yf

def init():
    global filters
    prepare()
    a=np.arange(16)*np.pi/16
    h=[np.exp(-((Xf-u*np.cos(t))**2+(Yf-u*np.sin(t))**2)/(2*.032**2)) for u in [.240,.287] for t in a]
    filters=torch.cat([s.bank,torch.as_tensor(np.array(h),device='cuda',dtype=torch.complex64)])

def observe(x,dc):
    crop=lambda z:z[...,32:224,32:224]
    def peak(z):
        v,i=crop(z).flatten(-2).max(-1)
        return torch.stack([v,i//192-96,i%192-96],-1)
    t=s.fft(x)*s.support
    power=e.avg(t.abs().square(),11)/s.prior
    h=s.inv(t/torch.maximum(power,power.mean((-2,-1),keepdim=True)*1e-5).clamp_min(1e-24).sqrt()).real*dc
    en=e.avg(h.square(),13)
    energy=peak(en/crop(en).mean((-2,-1),keepdim=True).clamp_min(1e-18))
    u=s.fft(h)*s.support
    def group(bank,original):
        score=s.inv(u[:,None]*bank).abs().square()
        score=score/crop(score).mean((-2,-1),keepdim=True).clamp_min(1e-18)
        score[:,:16 if original else 32]*=2
        return peak(score.amax(1))
    return torch.stack([energy,group(filters[:28],True),group(filters[28:],False)],1)

def score(z):
    return observe(s.physical(z),s.intensity(z))

def newscene(b,c,i):
    base,old,ph,xy=s.scene(77002+b,b,3000*c+i)
    g=np.random.default_rng([77010,b,c,i])
    a=g.uniform(0,2*np.pi)
    u=X*np.cos(a)+Y*np.sin(a)
    v=Y*np.cos(a)-X*np.sin(a)
    f=(i//2)%4
    if f==0:
        z=np.exp(-(u-.035*v*v)**2/1.5-v*v/165)
    elif f==1:
        z=np.exp(-(np.hypot(u,v)-g.uniform(4,8))**2/1.4)
    elif f==2:
        d=g.uniform(2.3,5)
        z=np.exp(-((abs(u)-d)**2+v*v)/1.8)
    else:
        z=g.normal(size=X.shape)*np.exp(-(X*X+Y*Y)/160)
    y,x=xy
    h=ifft2(fft2(z)*band*np.exp(-2j*np.pi*(y*Yf+x*Xf))).real
    h*=g.choice([-1,1])*[.08,.17][i%2]/abs(h).max()
    return base,old,h,ph,xy

def block(b,c,i,stress=False):
    base,old,h,ph,xy=map(np.array,zip(*(newscene(b,c,j) for j in range(i,i+8))))
    if stress:
        base=base*(.85+.25*X/128)
    gt=np.concatenate([base,base+old,base+h])
    assert gt.min()>0 and gt.max()<1
    n=[450,900][c%2]
    clean=e.forward(e.gpu(gt),e.gpu(np.tile(ph,(3,1))),[.4,.8][c//2])
    r,u,v=clean.chunk(3)
    assert max((x-r).mean(2).abs().max().item() for x in (u,v))<1e-10
    d=lambda x:((x.sqrt()-r.sqrt())**2).sum((1,2,3,4))*n/2
    gen=torch.Generator(device='cuda').manual_seed((77022+int(stress))*100000+b*10000+c*1000+i)
    z=torch.poisson(clean*n,generator=gen)/n
    if stress:
        z=(z+torch.randn(z.shape,dtype=z.dtype,device=z.device,generator=gen)*5/n).clamp_min(0)
    return z,xy,torch.stack([d(u),d(v)],1).tolist()

def fingerprint(z):
    return hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest()
def run(b,c,i,stress=False):
    z,xy,dist=block(b,c,i,stress)
    val=torch.stack([score(x) for x in z.chunk(3)],1).tolist()
    return [[b,c,i+j,xy[j].tolist(),dist[j],fingerprint(z[j::8]),val[j]] for j in range(8)]

@torch.inference_mode()
def main(tag):
    t=time.time()
    init()
    assert tag.isalnum() and tag.startswith('context')
    p=root/tag
    p.mkdir(exist_ok=False)
    parent=root/'contextconfirm01'
    read=lambda f:json.loads((parent/f).read_text())
    ref=read('cal.json')
    assert read('lock.json')['cal']==digest(parent/'cal.json')
    save(p/'protocol.json',dict(plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_D78.md'),code=digest(Path(__file__)),
         parent=digest(parent/'lock.json'),methods=['energy','bank','direction'],streams=[77002,77003,77004,77005]))
    cal=[]
    for b in range(2):
        for c in range(4):
            for i in range(0,128,16):
                z,*_=s.batch(76801,b,c,i,16,True)
                out=score(z).tolist()
                for j,v in enumerate(out):
                    r=ref[len(cal)]
                    assert r['sha']==[fingerprint(z[j])] and np.allclose(v[:2],r['neg'][1:],atol=.0001)
                    cal.append(v)
    save(p/'cal.json',cal)
    cuts=np.sort(np.array(cal)[:,:,0],axis=0)[-51].tolist()
    cuts[:2]=read('lock.json')['cuts'][1:]
    save(p/'lock.json',dict(cuts=cuts,cal=digest(p/'cal.json')))
    lock=digest(p/'lock.json')
    print('locked',cuts,flush=True)
    for b in range(4):
        assert lock==digest(p/'lock.json')
        rows=[x for c in range(4) for i in range(0,192,8) for x in run(b,c,i)]
        save(p/f'test{b}.json',rows)
        print(b,time.time()-t,flush=True)
    save(p/'complete.json',dict(lock=lock,seconds=time.time()-t,files=[digest(p/f'test{b}.json') for b in range(4)]))
if __name__=='__main__':
    main(sys.argv[1])
