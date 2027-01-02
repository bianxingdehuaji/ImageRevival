"""Prelocked Aniso known-template score replication."""
from ie_e_noise import *
def infer(net,x,k,t):
    v=net.head(x)
    g=net.body[:-1](v)
    a=net.tail[0](v+net.body[-1](g))
    y=net.tail[2](a.relu())[:,0]
    out=y.clip(0,1)
    def read(z,n):return F.conv2d(z,k[n])[:,0]
    return [x[:,3:6].sum(1),read(g,'rg5'),read(a,'linear'),read(a.relu(),'relu'),y,out],out.cpu().numpy()
@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    nets={i:nets[i] for i in (173,195,197)}
    cv2.setNumThreads(1);h.init()
    probe=root/'probecontrol01/probes.json'
    ks=kernels(load(probe))
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_F_plan.md'),weights={i:hashes[str(i)] for i in nets},probe=digest(probe),names=['LLR','physical','front','RG5','linear','relu','pre','out']))
    metrics=[];cal=[]
    def prepare1(z):
        return b.compute_arm_hr_feature('full9',z).mean(0),c.compute_aniso_diff_wiener_9ch(z,known_carriers_cyc_hr=K)
    with ThreadPoolExecutor(6) as pool:
        for test in (0,1):
            for offset in range(0,256 if test else 512,8):
                rows=[];pending=[]
                for i in range(offset,offset+8):
                    raw,gt,target,row=sample(i+(7000 if test else 6000),True)
                    clean=raw[4:]
                    gen=torch.Generator(device='cuda').manual_seed(779800000+i)
                    y=torch.poisson(clean.repeat(3,1,1,1,1)*900,generator=gen)/900 if test else raw[:2]
                    v,u=clean.chunk(2)
                    llr=torch.stack([(900*(r*(u/v).log()-(u-v))).sum((1,2,3,4)) for r in y.split(2)]).flatten()
                    data=(y.cpu().numpy()+.04).astype('f').reshape(-1,9,128,128)
                    row.pop('llr')
                    row.update(sha=hashlib.sha256(data.tobytes()).hexdigest(),runs={})
                    wf,ft=zip(*pool.map(prepare1,data))
                    phys=s.physical(y)
                    for rid in ([173,195,197] if test and i<128 else [173]):
                        n=len(y) if rid==173 else 4
                        x=torch.as_tensor(np.stack([np.concatenate([q,psf]) for q in ft[:n]]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                        m,out=infer(nets[rid],x,ks[rid],target)
                        if i==0:np.testing.assert_allclose(nets[rid](x)[:,0].clip(0,1).cpu().numpy(),out,atol=1e-5)
                        t=e.gpu(target).repeat(n//2,1,1)
                        score=torch.stack([llr[:n]]+[(z*t).sum((1,2))/t.square().sum((1,2)) for z in [phys[:n]]+m],1)
                        assert torch.isfinite(score).all()
                        row['runs'][rid]=score.tolist()
                        pending.append(pool.submit(metrics_for,rid,test,i,out,list(gt[:4])*3,wf))
                    if not test:cal.append(row['runs'][173])
                    rows.append(row)
                for job in pending:metrics.extend(job.result())
                save(p/f'{test}_{offset}.json',rows)
                if offset%32==0:print(test,offset,round(time.time()-start),flush=True)
            if not test:save(p/'cuts.json',np.sort(cal,0)[-25].tolist())
    record(p,metrics,nets,start)
if __name__=='__main__':main(sys.argv[1])
