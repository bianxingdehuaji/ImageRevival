"""P0-D. Baseline-only gate predictions sealed before target exposure."""
from ie_compete import *
from scipy.ndimage import gaussian_filter
def build(i):
    j=24000+i
    a,_,t,ph,xy=h.newscene(3,3,j)
    texture=h.newscene(2,3,j)[0]
    gen=np.random.default_rng([77005,9000+j,997])
    v=gaussian_filter(gen.normal(size=a.shape),8,mode='wrap')
    dots=(gen.random(a.shape)<.024)&(v>v.std())
    def render(z):
        z=gaussian_filter(z.astype(float),1.1,mode='wrap')
        z-=z.mean()
        return .5+.29*z/abs(z).max()
    np.testing.assert_allclose(a,render(dots),atol=1e-12)
    uniform=render(gen.permutation(dots.ravel()).reshape(a.shape))
    rms=(texture-texture.mean())*(a.std()/texture.std())+a.mean()
    angle=np.random.default_rng([77701,3,j]).uniform(0,2*np.pi)
    return [.5+.60*(z-.5) for z in [a,texture,uniform,rms]],t*.08/abs(t).max(),ph,xy,angle
def states(i,bg):
    q=[(0,0),(3,.22),(40,.22)]
    if bg<2 and i<16:q+= [(j,.22) for j in [0,6,9,12,18,24]]+[(j,g) for g in [.11,.28] for j in [3,40]]
    return q
def make(i,bg,plus):
    backgrounds,t,ph,xy,ang=build(i)
    a=backgrounds[bg]
    rho=(Y-xy[0])**2+(X-xy[1])**2
    loc=rho<=100
    z=[];ov=[]
    for d,g in states(i,bg):
        v=np.exp(-((Y-xy[0]-d*np.sin(ang))**2+(X-xy[1]-d*np.cos(ang))**2)/(2*1.1**2))
        z.append(a+g*(v-v.mean()))
        if plus:ov.append(float((v*t*t).sum()/(t*t).sum()))
    z=np.stack(z)
    gt=z+t if plus else z
    assert gt.min()>0 and gt.max()<1
    def raw(x):return e.forward(e.gpu(x),e.gpu(np.tile(ph,(len(x),1))),.8)
    y=raw(gt)
    item=dict(i=i,bg=bg,xy=xy,conditions=states(i,bg),runs={})
    if plus:
        u=raw(z)
        item['bh']=(450*(y.sqrt()-u.sqrt()).square().sum((1,2,3,4))).tolist()
        item['overlap']=ov
        item['err']=float(((y-u)-(y-u)[:1]).abs().max())
        assert item['err']<1e-10
    else:
        item.update(std=float(a.std()),density=float((a>.52).mean()),local=float(a[loc].std()))
    raw9=(y.cpu().numpy()+.04).astype('f').reshape(-1,9,128,128)
    item['sha']=hashlib.sha256(raw9.tobytes()).hexdigest()
    return item,raw9,gt,t,loc
def forward(net,x,loc):
    v=net.head(x)
    u=net.tail[0](v+net.body(v))
    y=net.tail[2](u.relu())[:,0]
    g=u[:,:,loc]>0
    return y.clip(0,1).cpu().numpy(),(g!=g[:1]).float().mean((1,2)).tolist()
@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    h.init()
    cv2.setNumThreads(1)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_distance_plan.md'),ids=ids,weights=hashes))
    metrics=[]
    with ThreadPoolExecutor(6) as pool:
        for plus in [0,1]:
            seal={}
            for i in range(32):
                batch=[];pending=[]
                for bg in range(4):
                    row,raw,gt,t,loc=make(i,bg,plus)
                    wf,tf,af=zip(*pool.map(prepare,raw))
                    if plus:
                        old,r0,_,_,_=make(i,bg,0)
                        assert old['sha']==load(p/f'pred{i}.json')[bg]['sha']
                        _,tf0,af0=zip(*pool.map(prepare,r0))
                    if not plus:
                        row['wf']=np.sqrt(np.mean((np.array(wf)[:,loc]-wf[0][loc])**2,1)).tolist()
                    for name,ft in [('Two',tf),('Aniso',af)]:
                        x=torch.as_tensor(np.stack([np.concatenate([w,psf]) for w in ft]),device='cuda',dtype=torch.float32)
                        for seed,rid in enumerate(ids[name] if bg<2 and i<16 else ids[name][:1]):
                            z=(x[:3] if seed else x).contiguous(memory_format=torch.channels_last)
                            y,flips=forward(nets[rid],z,torch.as_tensor(loc,device='cuda'))
                            if bg+i==0:np.testing.assert_allclose(nets[rid](z)[:,0].clip(0,1).cpu().numpy(),y,atol=1e-5)
                            if not plus:
                                v=z[:,:9,:, :][:,:,torch.as_tensor(loc,device='cuda')]
                                row['runs'][rid]=dict(flip=flips,inp=(v-v[:1]).square().mean((1,2)).sqrt().tolist())
                            else:
                                base=load(p/f'pred{i}.json')[bg]['runs'][str(rid)]['hash']
                                row['runs'][rid]={}
                            row['runs'][rid]['hash']=hashlib.sha256(y.tobytes()).hexdigest()
                            # projection on target only used in second pass, replay background for subtraction
                            if plus:
                                ref=(tf0,af0)
                                arr=ref[0 if name=='Two' else 1]
                                xx=torch.as_tensor(np.stack([np.concatenate([w,psf]) for w in arr[:len(y)]]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                                u,_=forward(nets[rid],xx,torch.as_tensor(loc,device='cuda'))
                                assert hashlib.sha256(u.tobytes()).hexdigest()==base
                                row['runs'][rid]['gain']=(((y-u)*t).sum((1,2))/(t*t).sum()).tolist()
                            pending.append(pool.submit(metrics_for,rid,bg,i+100*plus,y,gt,wf))
                    batch.append(row)
                for f in pending:metrics.extend(f.result())
                file=p/f'{"truth" if plus else "pred"}{i}.json'
                save(file,batch)
                seal[file.name]=digest(file)
                if i%2==0:print(plus,i,round(time.time()-start),flush=True)
            save(p/('outcomes.json' if plus else 'seal.json'),seal)
    record(p,metrics,nets,start)
if __name__=='__main__':main(sys.argv[1])
