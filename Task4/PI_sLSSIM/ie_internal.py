"""Internal same-position response diagnostic, frozen weights, no images saved."""
import ie_hold as h
from ie_single import (torch,root,save,load,Path,digest,psf,np,time,sys,setup,ids,
                      record,b,hashlib,PROJECT_ROOT,kernels,metrics_for)
from ie_probe import two,c,K,F
from concurrent.futures import ThreadPoolExecutor
import cv2
e=h.e
layers=['input','head','rg1','rg2','rg3','rg4','rg5','body','joined','linear','relu','pre','post']
readouts=['front','front9','input3','rg5','linear','relu','native','out9']
tail=['skip','body','total','clipped','fixed','allopen','abschannels','relerr','gateflip','projected_abs','projected_err']
def make(bg,i):
    ref=load(root/'contextholdmatch01'/f'equal{bg}.json')[576+i:576+i+8]
    base,old,u,ph,xy=map(np.array,zip(*(h.newscene(bg,3,j) for j in range(i,i+8))))
    assert all(row[:4]==[bg,3,i+j,xy[j].tolist()] for j,row in enumerate(ref))
    amp=np.array([r[5] for r in ref]).T[:,:,None,None]
    clean=e.forward(e.gpu(np.concatenate([base,base+old,base+u])),e.gpu(np.tile(ph,(3,1))),.8)
    r=clean[:8].repeat(2,1,1,1,1)
    z=r+(clean[8:]-r)*e.gpu(amp.reshape(16,1,1,1,1))
    gen=torch.Generator(device='cuda').manual_seed(771010000+bg*10000+3000+i)
    plus=torch.poisson(z*900,generator=gen)/900
    z0,_,_=h.block(bg,3,i)
    assert all(h.fingerprint(z0[j::8])==row[5] for j,row in enumerate(load(root/'contexthold01'/f'test{bg}.json')[576+i:576+i+8]))
    val=torch.stack([h.score(x) for x in plus.chunk(2)],1).cpu().numpy()
    assert np.allclose(val,np.array([v[6] for v in ref]),atol=.0001)
    raw=torch.stack([clean[:8],*z.chunk(2),z0[:8],*plus.chunk(2)],1)
    t=np.stack([old,u])*amp
    gt=np.stack([base,base+t[0],base+t[1]],1)
    return (raw.cpu().numpy()+.04).reshape(8,6,9,128,128).astype('f'),gt,t.transpose(1,0,2,3).astype('f')
def prepare(raw):
    wf=b.compute_arm_hr_feature('full9',raw).mean(0)
    return wf,two(raw,K,0,0.),c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=K)

def rotate(v,ph):
    return torch.fft.irfft2(torch.fft.rfft2(v)*ph,s=(256,256))

def inspect(net,x,t,k,verify):
    def d(v):
        return v[[1,2,3,4,6,7]]-v[[0,0,0,0,5,5]]
    def conv(layer,v):
        return F.conv2d(v,layer.weight,padding=layer.padding)
    def filt(v,name):
        w=k[name]
        return F.conv2d(v,w,padding=w.shape[2]//2)
    def dot(a,b):
        return (a*b).sum((-2,-1))
    roi=t[:,:,32:224,32:224]
    en=dot(t,t)
    er=dot(roi,roi)
    def norm(z,target,energy):
        a=dot(z,target)
        power=dot(z,z).sum(1)
        return (a.square().sum(1)/(power*energy[:,0]).clamp_min(1e-30)).sqrt(),power.sqrt()
    stats=[]
    def add(v):
        z=d(v)
        stats.append(torch.stack([*norm(z,t,en),*norm(z[:,:,32:224,32:224],roi,er)],1))
    def gain(z):
        return (dot(z,t)/en)[:,0]
    def cosine(z):
        z=z[:,:,32:224,32:224]
        return (dot(z,roi)/(dot(z,z)*er).clamp_min(1e-30).sqrt())[:,0]
    xi=x[:,:9]
    add(xi)
    head=net.head(x)
    add(head)
    v=head
    for g in net.body[:-1]:
        v=g(v)
        add(v)
    body=net.body[-1](v)
    add(body)
    joined=head+body
    add(joined)
    a=net.tail[0](joined)
    add(a)
    act=a.relu()
    add(act)
    y=net.tail[2](act)
    add(y)
    out=y.clip(0,1)
    add(out)
    if verify:
        torch.testing.assert_close(net(x),y,rtol=1e-5,atol=1e-5)
    da=d(a)
    gate=torch.where(da!=0,d(act)/da,(a[[0,0,0,0,5,5]]>0).float())
    fixed=(a[[0,0,0,0,5,5]]>0).float()
    last=net.tail[2]
    shallow=conv(last,gate*conv(net.tail[0],d(head)))
    deep=conv(last,gate*conv(net.tail[0],d(body)))
    err=(shallow+deep-d(y)).abs().flatten(1).amax(1)
    adj=F.conv_transpose2d(t,last.weight,padding=last.padding)
    part=dot(adj,d(act))/en
    comp=torch.stack([gain(shallow),gain(deep),gain(d(y)),gain(d(out)),gain(conv(last,fixed*da)),
        gain(conv(last,da)),part.abs().sum(1),err,((gate-fixed).abs()>1e-4).float().mean((1,2,3)),
        part.sum(1).abs(),(part.sum(1)-gain(d(y))).abs()],1)
    assert len(stats)==len(layers)
    front=xi[:,:1] if k['input3'].shape[1]==1 else xi[:,3:6].sum(1,keepdim=True)
    inp=xi[:,:1] if k['input3'].shape[1]==1 else xi
    maps=[d(front),filt(d(front),'front9'),filt(d(inp),'input3'),filt(d(v),'rg5'),
          filt(da,'linear'),filt(d(act),'relu'),d(out),filt(d(out),'out9')]
    pro=torch.stack([cosine(z) for z in maps],1)
    return dict(layer=torch.stack(stats,1).tolist(),probe=pro.tolist(),tail=comp.tolist()),out[[0,1,2,5,6,7],0].cpu().numpy()

@torch.inference_mode()
def main(tag):
    t0=time.time()
    p,nets,hashes=setup(tag)
    cv2.setNumThreads(1)
    h.init()
    path=root/'probecontrol01/probes.json'
    ks=kernels(load(path))
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_internal_plan.md'),
        weights=hashes,ids=ids,probe=digest(path),layers=layers,readouts=readouts,tail=tail,
        order=['original','novel','phase_original','phase_novel','noisy_original','noisy_novel'],
        columns=['fullA','fullNorm','roiA','roiNorm']))
    allmetrics=[]
    with ThreadPoolExecutor(6) as pool:
        for bg in range(4):
            for i in range(0,24,8):
                raw,gt,tt=make(bg,i)
                jobs=[[pool.submit(prepare,z) for z in stack] for stack in raw]
                rows=[]
                for j in range(8):
                    wf,twoft,an=zip(*(v.result() for v in jobs[j]))
                    rng=np.random.default_rng([77201,bg,i+j])
                    ph=torch.as_tensor(np.fft.rfft2(rng.normal(size=(256,256))),device='cuda',dtype=torch.complex64)
                    ph/=ph.abs()
                    ph[0,0]=1
                    target=torch.as_tensor(tt[j][:,None],device='cuda')
                    tt0=torch.cat([target,rotate(target,ph),target])
                    item=dict(bg=bg,i=i+j,en=target.square().sum((1,2,3)).tolist(),sha=hashlib.sha256(raw[j].tobytes()).hexdigest(),runs={},metrics=[])
                    for n,arr in [('Two',twoft),('Aniso',an)]:
                        x=torch.as_tensor(np.stack([np.concatenate([z,psf]) for z in arr]),device='cuda',dtype=torch.float32)
                        xp=x[:1]+rotate(x[1:3]-x[:1],ph)
                        x=torch.cat([x[:3],xp,x[3:]]).contiguous(memory_format=torch.channels_last)
                        for rid in ids[n]:
                            a,y=inspect(nets[rid],x,tt0,ks[rid],bg+i+j==0)
                            item['runs'][rid]=a
                            item['metrics']+=metrics_for(rid,bg,i+j,y,list(gt[j])*2,wf)
                    rows.append(item)
                    allmetrics.extend(item['metrics'])
                save(p/f'b{bg}_{i}.json',rows)
                print(bg,i,round(time.time()-t0,2),flush=True)
    assert len(allmetrics)==3456
    record(p,allmetrics,nets,t0)
if __name__=='__main__':
    main(sys.argv[1])
