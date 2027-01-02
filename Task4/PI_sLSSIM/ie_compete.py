"""P0-C noise-free factorial and post-frontend intervention."""
from ie_internal import *
from ie_axis_dev import X,Y
cols=['front','front9','rg5','linear','relu','pre','post','upstream','gate','norm','resid']
def scene(bg,i):
    base,_,t,ph,xy=h.newscene(bg,3,20000+i)
    base=.5+.60*(base-.5)
    t=t*.08/abs(t).max()
    a=np.random.default_rng([77701,bg,i]).uniform(0,2*np.pi)
    def dot(d):
        z=.22*np.exp(-((Y-xy[0]-d*np.sin(a))**2+(X-xy[1]-d*np.cos(a))**2)/(2*1.1**2))
        return z-z.mean()
    z=np.stack([base,base+dot(3),base+dot(40)])
    gt=np.stack([z,z+t],1).reshape(6,256,256)
    assert gt.min()>0 and gt.max()<1
    raw=e.forward(e.gpu(gt),e.gpu(np.tile(ph,(6,1))),.8)
    d=raw[1::2]-raw[::2]
    err=float((d-d[:1]).abs().max())
    assert err<1e-10
    dist=450*(raw[1::2].sqrt()-raw[::2].sqrt()).square().sum((1,2,3,4))
    assert dist.min()>0
    return (raw.cpu().numpy()+.04).astype('f').reshape(6,9,128,128),gt,t,dict(i=i,xy=xy,angle=a,err=err,dist=dist.tolist())
def probe(net,z,k,t,verify):
    x=torch.cat([z,z[[2,4]]+(z[1:2]-z[:1])]).contiguous(memory_format=torch.channels_last)
    def diff(v):return v[[1,3,5,6,7]]-v[[0,2,4,2,4]]
    def proj(v):return (v*t).sum((1,2,3))/t.square().sum()
    def filt(v,key):
        w=k[key]
        return proj(F.conv2d(diff(v),w,padding=w.shape[2]//2))
    front=x[:,:1] if k['input3'].shape[1]==1 else x[:,3:6].sum(1,keepdim=True)
    head=net.head(x)
    v=net.body[:-1](head)
    u=net.tail[0](head+net.body[-1](v))
    r=u.relu()
    last=net.tail[2]
    y=last(r)
    if verify:torch.testing.assert_close(net(x),y,atol=1e-5,rtol=1e-5)
    out=y.clip(0,1)
    du=diff(u)
    gate=torch.where(du!=0,diff(r)/du,(u[[0,2,4,2,4]]>0).float())
    def tail(a):return proj(F.conv2d(a,last.weight,padding=last.padding))
    upstream=tail(gate[:1]*(du-du[:1]))
    switch=tail((gate-gate[:1])*du)
    pre=proj(diff(y))
    resid=pre-pre[0]-upstream-switch
    assert resid.abs().max()<1e-4
    norm=diff(out).flatten(1).norm(dim=1)/t.norm()
    val=torch.stack([proj(diff(front)),filt(front,'front9'),filt(v,'rg5'),filt(u,'linear'),filt(r,'relu'),
                     pre,proj(diff(out)),upstream,switch,norm,resid],1)
    assert torch.isfinite(val).all()
    return val.tolist(),out[:6,0].cpu().numpy()
@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    h.init()
    cv2.setNumThreads(1)
    path=root/'probecontrol01/probes.json'
    ks=kernels(load(path))
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_compete_plan.md'),weights=hashes,ids=ids,probe=digest(path),cols=cols))
    metrics=[]
    with ThreadPoolExecutor(6) as pool:
        for bg in range(4):
            for i in range(0,16,4):
                rows=[]
                data=[scene(bg,j) for j in range(i,i+4)]
                jobs=[[pool.submit(prepare,w) for w in q[0]] for q in data]
                pending=[]
                for (raw,gt,t,row),js in zip(data,jobs):
                    wf,tf,af=zip(*(q.result() for q in js))
                    row.update(sha=hashlib.sha256(raw.tobytes()).hexdigest(),runs={})
                    target=e.gpu(t).float()[None,None]
                    for n,ft in [('Two',tf),('Aniso',af)]:
                        x=torch.as_tensor(np.stack([np.concatenate([w,psf]) for w in ft]),device='cuda',dtype=torch.float32)
                        for rid in ids[n]:
                            val,y=probe(nets[rid],x,ks[rid],target,bg+row['i']==0)
                            row['runs'][rid]=val
                            pending.append(pool.submit(metrics_for,rid,bg,row['i'],y,gt,wf))
                    rows.append(row)
                for job in pending:metrics.extend(job.result())
                save(p/f'{bg}_{i}.json',rows)
                print(bg,i,round(time.time()-start),flush=True)
    record(p,metrics,nets,start)
if __name__=='__main__':main(sys.argv[1])
