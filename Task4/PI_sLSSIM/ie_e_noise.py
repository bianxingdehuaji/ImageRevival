"""P0-E4. Sealed negative cutoffs; matched Poisson exposures."""
from ie_distance import *
from ie_cancel import energy,peaks,s
names=['physical','TwoFront','TwoRG','Two','AnisoFront','AnisoRG','Aniso']
def point(xy,ang,d):
    v=np.exp(-((Y-xy[0]-d*np.sin(ang))**2+(X-xy[1]-d*np.cos(ang))**2)/(2*1.1**2))
    return v-v.mean()
def sample(i,test):
    bb,t,ph,xy,ang=build(i)
    z=np.stack([bb[0]+.22*point(xy,ang,d) for d in (3,40)]+[bb[0]])
    def render(g):return e.forward(e.gpu(g),e.gpu(np.tile(ph,(len(g),1))),.8)
    a,b0=render(np.concatenate([z,z+t])).chunk(2)
    change=b0-a
    def dist(x):
        return 450*((a+x.reshape(-1,1,1,1,1)*change).sqrt()-a.sqrt()).square().sum((1,2,3,4))
    lo=e.gpu(np.full(3,.94));hi=e.gpu(np.full(3,1.06))
    ref=dist(torch.ones_like(lo))[-1]
    for _ in range(35):
        mid=(lo+hi)/2
        less=dist(mid)<ref
        lo,hi=torch.where(less,mid,lo),torch.where(less,hi,mid)
    scale=mid[:2].cpu().numpy()
    target=t*scale[:,None,None]
    g=np.concatenate([z[:2],z[:2]+target])
    assert g.min()>0 and g.max()<1
    clean=render(g)
    v,u=clean.chunk(2)
    bh=450*(u.sqrt()-v.sqrt()).square().sum((1,2,3,4))
    err=float((bh/ref-1).abs().max())
    assert err<1e-8
    gen=torch.Generator(device='cuda').manual_seed(778100000+i)
    noisy=torch.poisson(clean[:4 if test else 2]*900,generator=gen)/900
    ratio=(u/v).log()
    llr=[(900*(r*ratio-(u-v))).sum((1,2,3,4)).tolist() for r in noisy.split(2)]
    raw=torch.cat([noisy,clean]) if test else noisy
    gt=np.concatenate([g,g]) if test else g[:2]
    return raw,gt,target,dict(i=i,xy=xy,scale=scale.tolist(),err=err,bh=float(ref),llr=llr)
def readouts(x,net,k,n):
    v=net.head(x)
    h5=net.body[:-1](v)
    y=net.tail(v+net.body[-1](h5))[:,0].clip(0,1)
    f=x[:,0] if n=='Two' else x[:,3:6].sum(1)
    return [f,F.conv2d(h5,k['rg5'])[:,0],y]
@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    nets={i:nets[i] for i in (138,173)}
    cv2.setNumThreads(1);h.init()
    probe=root/'probecontrol01/probes.json'
    ks=kernels(load(probe))
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_E_plan.md'),weights={i:hashes[str(i)] for i in nets},names=names,probe=digest(probe)))
    r=torch.arange(256,device='cuda')
    w0=(torch.minimum(r,255-r).clamp_max(32)*np.pi/64).sin().square()
    win=w0[:,None]*w0[None,:]
    metrics=[];cal=[]
    with ThreadPoolExecutor(6) as pool:
        for test in (0,1):
            for offset in range(0,256 if test else 128,8):
                rows=[];jobs=[]
                for i in range(offset,offset+8):
                    raw,gt,target,row=sample(i+(4200 if test else 4000),test)
                    data=(raw.cpu().numpy()+.04).astype('f').reshape(-1,9,128,128)
                    row['sha']=hashlib.sha256(data.tobytes()).hexdigest()
                    wf,tf,af=zip(*pool.map(prepare,data))
                    maps=[s.physical(raw)]
                    for n,rid,ft in [('Two',138,tf),('Aniso',173,af)]:
                        x=torch.as_tensor(np.stack([np.concatenate([a,psf]) for a in ft]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                        m=readouts(x,nets[rid],ks[rid],n)
                        if i==0:torch.testing.assert_close(nets[rid](x)[:,0].clip(0,1),m[2],atol=1e-5,rtol=1e-5)
                        maps.extend(m)
                        jobs.append(pool.submit(metrics_for,rid,test,i,m[2].cpu().numpy(),gt,wf))
                    a=torch.stack(maps,1)
                    tt=e.gpu(target)[:,None]
                    v=a.reshape(-1,2,7,256,256)
                    row['proj']=((v*tt).sum((-2,-1))/tt.square().sum((-2,-1))).tolist()
                    z=((a-a.mean((-2,-1),keepdim=True))*win).flatten(0,1)
                    row['peak']=peaks(energy(z,s.intensity(raw).repeat_interleave(7,0))).reshape(-1,2,7,3).tolist()
                    rows.append(row)
                    if not test:cal.append(np.stack([row['proj'][0],np.array(row['peak'])[0,:,:,0]]))
                for f in jobs:metrics.extend(f.result())
                save(p/f'{test}_{offset}.json',rows)
                if offset%32==0:print(test,offset,round(time.time()-start),flush=True)
            if not test:save(p/'cuts.json',np.sort(cal,axis=0)[-6].tolist())
    record(p,metrics,nets,start)
if __name__=='__main__':main(sys.argv[1])
