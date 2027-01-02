"""Paired prior factorial and physical proposals. No fitting."""
from ie_cancel import *
channels=['physical','TwoFront','TwoRG','AnisoFront','AnisoRG']
levels=['L1','L2','L3','L4','raw1','raw3','confirm']
def maps(x,dc):
    t=s.fft(x)*s.support
    power=e.avg(t.abs().square(),11)/s.prior
    u=s.inv(t/torch.maximum(power,power.mean((-2,-1),keepdim=True)*1e-5).clamp_min(1e-24).sqrt()).real*dc
    a=e.avg(u.square(),13)[:,32:224,32:224]
    return a/a.mean((-2,-1),keepdim=True).clamp_min(1e-18),s.fft(u)*s.support,t
def candidates(a):
    # A contains only unlabelled energy maps [stack,method,y,x].
    w=a[:,0].clone()
    r=torch.arange(192,device=w.device)
    rows=[]
    for _ in range(5):
        k=w.flatten(1).argmax(1)
        y,x=k//192,k%192
        z=a.flatten(2).gather(2,k[:,None,None].expand(-1,len(channels),1)).squeeze(2)
        rows.append(torch.cat([y[:,None]-96,x[:,None]-96,z],1))
        w.masked_fill_((r[None,:,None]-y[:,None,None]).square()+(r[None,None,:]-x[:,None,None]).square()<=144,-1)
    q=torch.stack(rows,1)
    score=(q[:,:,2:]*q[:,:,2:3]).sqrt()
    v,k=score.max(1)
    yx=q[:,:,:2].gather(1,k[:,:,None].expand(-1,-1,2))
    return torch.cat([v[:,:,None],yx],2),q
def evalmaps(inputs,dc,target,xy):
    n=len(dc)
    a,w,t=[torch.stack(z,1) for z in zip(*(maps(x,dc) for x in inputs))]
    confirm,q=candidates(a)
    def top(z):return peaks(z.flatten(0,1)).reshape(n,5,3)
    blind=top(a)
    torch.testing.assert_close(blind[:,0],confirm[:,0])
    # Remove full ground-truth translation before correlation. No location in search.
    f=torch.fft.fftfreq(256,device='cuda',dtype=torch.float64)
    phase=f[:,None]*float(xy[0])+f[None,:]*float(xy[1])
    centered=s.fft(e.gpu(target))*torch.exp(2j*np.pi*phase)
    kernel=(torch.fft.ifftshift(s.inv(centered).real)/e.gpu(target).norm())
    ker=s.fft(kernel.float()).conj()
    def corr(z):
        u=s.inv(z*ker).real.abs()[:,:,32:224,32:224]
        return u/u.square().mean((-1,-2),keepdim=True).sqrt().clamp_min(1e-20)
    m=corr(w)
    raw=corr(t)
    y,x=np.rint(xy).astype(int)
    def local(z):
        v=z[:,:,y+96,x+96]
        return torch.stack([v,v*0+y,v*0+x],2)
    vals=torch.stack([local(m),local(a),top(m),blind,local(raw),top(raw),confirm],1)
    assert torch.isfinite(vals).all()
    return vals.tolist(),q.tolist()
@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    nets={i:nets[i] for i in (138,173)}
    cv2.setNumThreads(1)
    h.init()
    path=root/'probecontrol01/probes.json'
    ks=kernels(load(path))
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_L23_plan.md'),weights={i:hashes[str(i)] for i in nets},probe=digest(path),channels=channels,levels=levels))
    metrics=[]
    cal=[]
    with ThreadPoolExecutor(6) as pool:
        for test in (0,1):
            for bg in range(4):
                for i in range(0,128 if test else 96,8):
                    offset=5120 if test else 4096
                    base,_,u,ph,xy=map(np.array,zip(*(h.newscene(bg,3,offset+i+j) for j in range(8))))
                    gt=np.stack([base,base+u],1)[:,:1+test]
                    assert gt.min()>0 and gt.max()<1
                    clean=e.forward(e.gpu(gt.reshape(-1,256,256)),e.gpu(np.repeat(ph,1+test,0)),.8)
                    gen=torch.Generator(device='cuda').manual_seed(774010000+10000*test+1000*bg+i)
                    raw=torch.poisson(clean*900,generator=gen)/900
                    dc=s.intensity(raw)
                    phys=s.physical(raw)
                    data=(raw.reshape(8,1+test,9,128,128).cpu().numpy()+.04).astype('f')
                    jobs=[[pool.submit(prepare,w) for w in a] for a in data]
                    rows=[]
                    for j in range(8):
                        sl=slice(j*(1+test),(j+1)*(1+test))
                        inputs=[phys[sl]]
                        wf,tf,af=zip(*(q.result() for q in jobs[j]))
                        for n,ft in [('Two',tf),('Aniso',af)]:
                            x=torch.as_tensor(np.stack([np.concatenate([w,psf]) for w in ft]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                            rid=ids[n][0]
                            a,y,_=run(nets[rid],x,ks[rid],n,None)
                            inputs.extend(a[:2])
                            metrics.extend(metrics_for(rid,bg,offset+i+j,y,gt[j],wf))
                        vals,q=evalmaps(inputs,dc[sl],u[j],xy[j])
                        if not test:cal.append(vals[0])
                        rows.append(dict(xy=xy[j].tolist(),peaks=vals,proposals=q,sha=hashlib.sha256(data[j].tobytes()).hexdigest()))
                    save(p/f'{test}_{bg}_{i}.json',rows)
                    if i%32==0:print(test,bg,i,round(time.time()-start),flush=True)
            if not test:save(p/'cuts.json',np.sort(np.array(cal)[:,:,:,0],0)[-19].tolist())
    record(p,metrics,nets,start)
if __name__=='__main__':main(sys.argv[1])
