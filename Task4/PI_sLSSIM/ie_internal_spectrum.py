"""Paired equal-amplitude spectra, phase preserved. Diagnostic, no training."""
import ie_internal as m
from ie_internal import torch,root,save,Path,digest,np,time,sys,setup,ids,hashlib,PROJECT_ROOT,metrics_for,record,psf,h,e
from concurrent.futures import ThreadPoolExecutor

def generate(bg,i):
    base,old,new,ph,xy=h.newscene(bg,3,i)
    src=np.stack([old,new])
    u=np.fft.rfft2(src.astype(np.float64))
    mag=np.sqrt(abs(u[0])*abs(u[1]))*h.band[:,:129]
    w=mag*np.exp(1j*np.angle(u))
    w[:,129:,0]=w[:,127:0:-1,0].conj()
    obj=np.fft.irfft2(w,s=(256,256))
    obj*=.17/abs(obj).max()
    spec=abs(np.fft.fft2(obj))
    diff=np.linalg.norm(spec[0]-spec[1])/np.linalg.norm(spec[0])
    assert diff<1e-10
    def norm(a):
        return np.linalg.norm(a.reshape(2,-1),axis=1)
    info=dict(bg=bg,i=i,error=float(diff),peak=abs(obj).max((1,2)).tolist(),
         similarity=((src*obj).sum((1,2))/norm(obj)/norm(src)).tolist(),
         power=(norm(obj)**2).tolist(),roi=((norm(obj[:,32:224,32:224])/norm(obj))**2).tolist())
    gt=np.concatenate([base[None],base[None]+obj])
    assert gt.min()>0 and gt.max()<1
    raw=np.array([e.opt.forward_sim_stack(z,e.OTF,ph,modulation=.8)[1] for z in gt])
    assert abs((raw[1:]-raw[0]).mean(2)).max()<1e-10
    raw=raw.reshape(3,9,128,128).astype('f')
    info['sha']=hashlib.sha256(raw.tobytes()).hexdigest()
    return info,gt,obj,[m.prepare(r) for r in raw]

def measure(net,x,t,verify):
    def delta(v):
        return v[1:]-v[:1]
    def align(v):
        a=(v*t).sum((2,3))
        norm=v.square().sum((1,2,3)).sqrt()
        energy=t.square().sum((1,2,3)).sqrt()
        return torch.stack([a.square().sum(1).sqrt()/norm/energy,norm],1)
    st=[]
    def add(x):
        st.append(align(delta(x)))
    add(x[:,:9])
    v=head=net.head(x)
    add(v)
    for g in net.body:
        v=g(v)
        add(v)
    join=v+head
    add(join)
    z=net.tail[0](join)
    add(z)
    act=z.relu()
    add(act)
    y=net.tail[2](act)
    add(y)
    post=y.clip(0,1)
    add(post)
    assert len(st)==len(m.layers)
    if verify:
        torch.testing.assert_close(net(x),y,rtol=1e-5,atol=1e-5)
    da=delta(z)
    gate=torch.where(da!=0,delta(act)/da,(z[:1]>0).float())
    def tail(u):
        def conv(fn,r):
            return m.F.conv2d(r,fn.weight,padding=fn.padding)
        return conv(net.tail[2],gate*conv(net.tail[0],delta(u)))
    a,b=tail(head),tail(v)
    assert (a+b-delta(y)).abs().max()<1e-4
    def gain(u):
        return (u*t).sum((1,2,3))/t.square().sum((1,2,3))
    return dict(layer=torch.stack(st,1).tolist(),gain=torch.stack([gain(a),gain(b),gain(delta(y)),gain(delta(post))],1).tolist()),post[:,0].cpu().numpy()

@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    m.cv2.setNumThreads(1)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),weights=hashes,plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_internal_spectrum.md'),
        ids=ids,layers=m.layers,columns=['fullA','fullNorm'],gain=['skip','body','pre','post']))
    metrics=[]
    with ThreadPoolExecutor(4) as pool:
        for bg in range(4):
            jobs=[pool.submit(generate,bg,i) for i in range(1,24,2)]
            rows=[]
            for j,job in enumerate(jobs):
                row,gt,obj,feats=job.result()
                wf,two,an=zip(*feats)
                row.update(runs={},metrics=[])
                t=torch.as_tensor(obj[:,None],device='cuda',dtype=torch.float32)
                for name,arr in [('Two',two),('Aniso',an)]:
                    x=torch.as_tensor(np.stack([np.concatenate([z,psf]) for z in arr]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                    for rid in ids[name]:
                        stats,y=measure(nets[rid],x,t,bg+j==0)
                        row['runs'][rid]=stats
                        row['metrics']+=metrics_for(rid,bg,row['i'],y,gt,wf)
                rows.append(row)
                metrics+=row['metrics']
            save(p/f'b{bg}.json',rows)
            print(bg,round(time.time()-start,2),flush=True)
    assert len(metrics)==864
    record(p,metrics,nets,start)
if __name__=='__main__':
    main(sys.argv[1])
