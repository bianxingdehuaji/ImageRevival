"""Fixed operating points and matched noise contrasts."""
from ie_internal import *
s=h.s
names=['physical']+[n+q for n in ids for q in ('front9','rg5','native','mix')]
def energy(x,dc):
    t=s.fft(x)*s.support
    power=e.avg(t.abs().square(),11)/s.prior
    u=s.inv(t/torch.maximum(power,power.mean((-2,-1),keepdim=True)*1e-5).clamp_min(1e-24).sqrt()).real*dc
    a=e.avg(u.square(),13)[:,32:224,32:224]
    return a/a.mean((-2,-1),keepdim=True).clamp_min(1e-18)
def peaks(a):
    v,i=a.flatten(1).max(1)
    return torch.stack([v,i//192-96,i%192-96],1)
def run(net,x,k,n,t):
    v=net.head(x)
    g=net.body[:-1](v)
    a=net.tail[0](v+net.body[-1](g)).relu()
    last=net.tail[2]
    y=last(a)
    f=x[:,:1] if n=='Two' else x[:,3:6].sum(1,keepdim=True)
    r=F.conv2d(g,k['rg5'])
    o=y.clip(0,1)
    maps=[F.conv2d(f,k['front9'],padding=4),r,o]
    z=None
    if t is not None:
        def diff(x):return torch.stack([x[3]-x[2],x[0]-x[2],x[1]-x[3],x[1]-x[0]])
        def proj(x):return (diff(x)*t).sum((-2,-1))/t.square().sum()
        adj=F.conv_transpose2d(t[None],last.weight,padding=last.padding)
        parts=(diff(a)*adj).sum((-2,-1))/t.square().sum()
        assert (parts.sum(1)-proj(y)[:,0]).abs().max()<1e-4
        z=torch.cat([parts.abs().sum(1,keepdim=True),proj(y),*(proj(w) for w in maps)],1).tolist()
    return [w[:2,0] for w in maps],o[:,0].cpu().numpy(),z

@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    cv2.setNumThreads(1)
    h.init()
    path=root/'probecontrol01/probes.json'
    ks=kernels(load(path))
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_cancel_plan.md'),weights=hashes,ids=ids,probe=digest(path),names=names))
    metrics=[]
    cal=[]
    with ThreadPoolExecutor(6) as pool:
        for test in (0,1):
            for bg in range(4):
                for i in range(0,96 if test else 64,8):
                    mech=test and i<16
                    offset=2560 if test else 2048
                    base,_,u,ph,xy=map(np.array,zip(*(h.newscene(bg,3,offset+i+j) for j in range(8))))
                    gt=np.stack([base,base+u],1)[:,:1+test]
                    assert gt.min()>0 and gt.max()<1
                    clean=e.forward(e.gpu(gt.reshape(-1,256,256)),e.gpu(np.repeat(ph,1+test,0)),.8)
                    gen=torch.Generator(device='cuda').manual_seed(773010000+10000*test+1000*bg+i)
                    raw=torch.poisson(clean*900,generator=gen)/900
                    dc=s.intensity(raw)
                    phys=energy(s.physical(raw),dc)
                    if mech:
                        clean=clean.reshape(8,2,9,128,128)
                        gt=np.tile(gt,(1,2,1,1))
                    z=raw.reshape(8,1+test,9,128,128)
                    if mech:z=torch.cat([z,clean],1)
                    data=(z.cpu().numpy()+.04).astype('f')
                    jobs=[[pool.submit(prepare,w) for w in a] for a in data]
                    rows=[]
                    for j in range(8):
                        sl=slice(j*(1+test),(j+1)*(1+test))
                        maps=[phys[sl]]
                        wf,tf,af=zip(*(q.result() for q in jobs[j]))
                        terms={}
                        t=e.gpu(u[j]).float()[None] if mech else None
                        for n,ft in [('Two',tf),('Aniso',af)]:
                            x=torch.as_tensor(np.stack([np.concatenate([w,psf]) for w in ft]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                            for rid in (ids[n] if mech else ids[n][:1]):
                                a,y,r=run(nets[rid],x,ks[rid],n,t)
                                if mech:terms[rid]=r
                                if rid==ids[n][0]:
                                    maps.extend(energy(w,dc[sl]) for w in a)
                                    maps.append((maps[0]+maps[-2])/2)
                                metrics.extend(metrics_for(rid,bg,offset+i+j,y,gt[j],wf))
                        vals=torch.stack([peaks(a) for a in maps],1).tolist()
                        if not test:cal.append(vals[0])
                        rows.append(dict(xy=xy[j].tolist() if test else None,peaks=vals,terms=terms,sha=hashlib.sha256(data[j].tobytes()).hexdigest()))
                    save(p/f'{test}_{bg}_{i}.json',rows)
                    if i%32==0:print(test,bg,i,round(time.time()-start),flush=True)
            if not test:save(p/'cuts.json',np.sort(np.array(cal)[:,:,0],0)[-12].tolist())
    record(p,metrics,nets,start)
if __name__=='__main__': main(sys.argv[1])
