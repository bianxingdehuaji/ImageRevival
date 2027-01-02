"""P0-B negative controls; never save images or refit readouts."""
from ie_l23 import *
from ie_single import outputs,stages
from ie_cancel import peaks
def analyse(x,dc,target,win):
    n,m=x.shape[:2]
    a=x.flatten(0,1)
    z=(a-a.mean((-2,-1),keepdim=True))*win
    en,_,t=maps(z,dc.repeat_interleave(m,0))
    std=en.std((-2,-1)).clamp_min(1e-10)
    peak=peaks(en)
    v=s.inv(t).real[:,32:224,32:224]
    r=target[None,32:224,32:224]
    gain=(v*r).sum((1,2))/r.square().sum()
    rms=v.square().mean((1,2)).sqrt()
    local=en[:,96,96]
    ans=torch.cat([peak,torch.stack([std,(peak[:,0]-1)/std,gain,rms,local],1)],1).view(n,m,-1)
    assert torch.isfinite(ans).all()
    return ans.tolist()
@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    nets={i:nets[i] for i in (138,173)}
    cv2.setNumThreads(1)
    h.init()
    path=root/'probecontrol01/probes.json'
    ks=kernels(load(path))
    r=torch.arange(256,device='cuda')
    w0=(torch.minimum(r,255-r).clamp_max(32)*np.pi/64).sin().square()
    win=w0[:,None]*w0[None,:]
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_tail_plan.md'),weights={i:hashes[str(i)] for i in nets},probe=digest(path),stages=stages))
    metrics=[]
    with ThreadPoolExecutor(5) as pool:
        for bg in range(4):
            for i in range(0,256,8):
                off=16000+i
                base,_,u,ph,xy=map(np.array,zip(*(h.newscene(bg,3,off+j) for j in range(8))))
                n=2 if i<32 else 1
                gt=np.stack([base,base+u],1)[:,:n]
                assert gt.min()>0 and gt.max()<1
                clean=e.forward(e.gpu(gt.reshape(-1,256,256)),e.gpu(np.repeat(ph,n,0)),.8).reshape(8,n,3,3,128,128)
                gen=torch.Generator(device='cuda').manual_seed(776010000+bg*1000+i)
                z=torch.poisson(clean*900,generator=gen)/900
                if i<32:
                    z=torch.cat([z,clean,torch.poisson(clean[:,:1]*900,generator=gen)/900],1)
                    gt=np.concatenate([gt,gt,gt[:,:1]],1)
                count=z.shape[1]
                raw=z.flatten(0,1)
                dc=s.intensity(raw)
                phys=s.physical(raw)
                data=(raw.cpu().numpy()+.04).astype('f').reshape(-1,9,128,128)
                jobs=[pool.submit(prepare,q) for q in data]
                rows=[]
                pending=[]
                for j in range(8):
                    sl=slice(j*count,(j+1)*count)
                    wf,tf,af=zip(*(q.result() for q in jobs[sl]))
                    row=dict(i=off+j,xy=xy[j].tolist(),sha=hashlib.sha256(data[sl].tobytes()).hexdigest())
                    stack=[phys[sl,None]]
                    for n,ft,rid in [('Two',tf,138),('Aniso',af,173)]:
                        x=torch.as_tensor(np.stack([np.concatenate([w,psf]) for w in ft]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                        a=outputs(n,x,rid,nets[rid],ks[rid])
                        if i+j==0:np.testing.assert_allclose(nets[rid](x)[:,0].clip(0,1).cpu().numpy(),a[:,6],atol=1e-5)
                        stack.append(torch.as_tensor(a,device='cuda'))
                        pending.append(pool.submit(metrics_for,rid,bg,off+j,a[:,6],gt[j],wf))
                    row['v']=analyse(torch.cat(stack,1),dc[sl],e.gpu(u[j]).float(),win)
                    rows.append(row)
                for j in pending:metrics.extend(j.result())
                save(p/f'{bg}_{i}.json',rows)
                if i%64==0:print(bg,i,round(time.time()-start),flush=True)
    record(p,metrics,nets,start)
if __name__=='__main__':main(sys.argv[1])
