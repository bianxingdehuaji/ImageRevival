"""Fixed last-readout counterfactuals on identical activations."""
from ie_e_noise import *
names=['physical','native','pre','probe','center','surround','dc','residual','halfSurround','halfCenter']
def scores(net,x,k,t,physical,check):
    v=net.head(x)
    a=net.tail[:2](v+net.body(v))
    last=net.tail[2]
    y=last(a)[:,0]
    out=y.clip(0,1)
    if check: torch.testing.assert_close(net(x)[:,0].clip(0,1),out,atol=1e-5,rtol=1e-5)
    w=last.weight
    t=t.repeat(len(x)//2,1,1)
    u=(t/t.square().sum((1,2),keepdim=True)).float()
    def proj(z):return (z.double()*u).sum((1,2))
    parts=(a*F.conv_transpose2d(u[:,None],w,padding=1)).sum((2,3),dtype=torch.float64)
    pre=proj(y)
    bias=last.bias.double()*u.double().sum((1,2))
    err=(parts.sum(1)+bias-pre).abs().max().item()
    assert err<1e-4,err
    center=proj(F.conv2d(a,w[:,:,1:2,1:2])[:,0])
    ring=pre-center-bias
    dc=proj(F.conv2d(a,w.sum((2,3),keepdim=True))[:,0])
    probe=proj(F.conv2d(a,k['relu'])[:,0])
    z=torch.stack([proj(physical),proj(out),pre,probe,center,ring,dc,pre-dc-bias,center+.5*ring,.5*center+ring],1)
    assert torch.isfinite(z).all()
    return dict(z=z.tolist(),parts=parts.tolist(),err=err),out.cpu().numpy()
@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    nets={i:nets[i] for i in (173,138)}
    cv2.setNumThreads(1);h.init()
    probe=root/'probecontrol01/probes.json'
    ks=kernels(load(probe))
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_G_plan.md'),weights={i:hashes[str(i)] for i in nets},probe=digest(probe),names=names))
    metrics=[];cal=[]
    with ThreadPoolExecutor(6) as pool:
        for test in (0,1):
            for offset in range(0,192 if test else 256,8):
                rows=[];jobs=[]
                for i in range(offset,offset+8):
                    raw,gt,target,row=sample(i+8000+1000*test,test)
                    raw=raw[:4 if test else 2]
                    data=(raw.cpu().numpy()+.04).astype('f').reshape(-1,9,128,128)
                    row.update(sha=hashlib.sha256(data.tobytes()).hexdigest(),runs={})
                    wf,tf,af=zip(*pool.map(prepare,data))
                    phys=s.physical(raw)
                    for rid,ft in [(173,af),(138,tf)]:
                        x=torch.as_tensor(np.stack([np.concatenate([q,psf]) for q in ft]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                        row['runs'][rid],out=scores(nets[rid],x,ks[rid],e.gpu(target),phys,i==0)
                        jobs.append(pool.submit(metrics_for,rid,test,i,out,gt,wf))
                    if not test:cal.append([row['runs'][r]['z'] for r in nets])
                    rows.append(row)
                for job in jobs:metrics.extend(job.result())
                save(p/f'{test}_{offset}.json',rows)
                if offset%32==0:print(test,offset,round(time.time()-start),flush=True)
            if not test:save(p/'cuts.json',np.sort(cal,0)[-12].tolist())
    record(p,metrics,nets,start)
if __name__=='__main__':main(sys.argv[1])
