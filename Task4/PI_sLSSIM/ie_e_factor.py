"""P0-E1 to E3. Matched global variance plus preserved local regions."""
from ie_e_noise import *
conditions=[(std,amp) for std in (.007,.014) for amp in (.11,.22)]+[(.0105,.165)]
def construct(i):
    bb,t,ph,xy,ang=build(4800+i)
    a,b0=[(x-x.mean())/x.std() for x in (bb[0],bb[2])]
    def radius(d):
        return np.hypot(Y-xy[0]-d*np.sin(ang),X-xy[1]-d*np.cos(ang))
    lock=(radius(0)<=12)|(radius(40)<=12)
    hybrid=b0.copy()
    hybrid[lock]=a[lock]
    hybrid[~lock]=(b0[~lock]-b0[~lock].mean())*(a[~lock].std()/b0[~lock].std())+a[~lock].mean()
    result=[]
    for x in (a,b0,hybrid):
        assert abs(x.std()-1)<1e-12 and abs(x.mean())<1e-12
        z=np.stack([.5+x*sd+amp*point(xy,ang,d) for sd,amp in conditions for d in [3,40]])
        gt=np.stack([z,z+t],1).reshape(-1,256,256)
        assert gt.min()>0 and gt.max()<1,(i,gt.min(),gt.max())
        result.append(gt)
    assert np.array_equal(result[0][:,lock],result[2][:,lock])
    return result,t,ph,xy,lock
@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    nets={i:nets[i] for i in (138,173)}
    cv2.setNumThreads(1);h.init()
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_E_plan.md'),weights={i:hashes[str(i)] for i in nets},conditions=conditions))
    metrics=[]
    with ThreadPoolExecutor(6) as pool:
        for i in range(16):
            rows=[];jobs=[]
            data,t,ph,xy,lock=construct(i)
            for bg,gt in enumerate(data):
                raw=e.forward(e.gpu(gt),e.gpu(np.tile(ph,(len(gt),1))),.8)
                change=raw[1::2]-raw[::2]
                err=float((change-change[:1]).abs().max())
                assert err<1e-10
                bh=450*(raw[1::2].sqrt()-raw[::2].sqrt()).square().sum((1,2,3,4))
                z=(raw.cpu().numpy()+.04).astype('f').reshape(-1,9,128,128)
                wf,tf,af=zip(*pool.map(prepare,z))
                row=dict(i=i,bg=bg,xy=xy,err=err,bh=bh.tolist(),sha=hashlib.sha256(z.tobytes()).hexdigest(),runs={})
                for rid,ft in [(138,tf),(173,af)]:
                    x=torch.as_tensor(np.stack([np.concatenate([a,psf]) for a in ft]),device='cuda',dtype=torch.float32)
                    y=torch.cat([nets[rid](v.contiguous(memory_format=torch.channels_last))[:,0].clip(0,1) for v in x.split(4)]).cpu().numpy()
                    v=x[:,0] if rid==138 else x[:,3:6].sum(1)
                    def gain(y):return (((y[1::2]-y[::2])*t).sum((1,2))/(t*t).sum()).reshape(5,2).tolist()
                    row['runs'][rid]=dict(gain=gain(y),front=gain(v.cpu().numpy()))
                    jobs.append(pool.submit(metrics_for,rid,bg,i,y,gt,wf))
                rows.append(row)
            for f in jobs:metrics.extend(f.result())
            save(p/f'b{i}.json',rows)
            print(i,round(time.time()-start),flush=True)
    record(p,metrics,nets,start)
if __name__=='__main__':
    if sys.argv[1]=='check':
        for i in range(16):construct(i)
        print('PASS')
    else:main(sys.argv[1])
