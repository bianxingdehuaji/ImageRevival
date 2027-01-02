"""Continuous position synthetic development test. No image storage or fitting."""
import ie_single as s
from ie_probe import model
from ie_single import (torch,root,save,load,Path,digest,source,K,OTF,opt,psf,
 np,time,sys,setup,features,ids,record,metrics_for,b,hashlib,PROJECT_ROOT,templates,kernels,
 classical_reconstruct_256,outputs,stages,grid,band,rad,X,Y,gaussian_filter,fft2,ifft2)
from scipy.ndimage import uniform_filter
extra={'Full9':[136,152,153],'C50':[219,221,220]}
rings=np.rint(rad*256).astype(int)
sub=np.digitize(rad,[.248,.285])
methods=['energy','radial','white','three','oracle']
crop=np.s_[32:224,32:224]


def pattern(f,a,g):
    u=np.cos(a)*X+np.sin(a)*Y
    v=np.cos(a)*Y-np.sin(a)*X
    if f==0:
        w=np.exp(-(u*u+v*v)/128)*np.cos(2*np.pi*(.26*u+.002*u*u)+g.uniform(0,6.28))
    elif f==1:
        w=sum(np.exp(-((u*np.cos(t)+v*np.sin(t))**2)/1.2-(v*np.cos(t)-u*np.sin(t)-6)**2/60)
              for t in [0.,2.1,4.2])
    else:
        w=g.normal(size=X.shape)*np.exp(-(u*u/200+v*v/75))
    z=ifft2(fft2(w)*band).real
    return z/abs(z).max()


def make(sp,i):
    g=np.random.default_rng([75111+sp,i])
    bg=i%2
    v=gaussian_filter(g.normal(size=X.shape),1.25,mode='wrap')
    v=np.tanh(v/v.std())
    if not bg:
        v=ifft2(fft2(v)*(rad<.19)).real
    base=.5+.29*v/abs(v).max()
    f=(i//4)%3
    amp=[.08,.17][(i//2)%2]
    count=(1+int((i//12)%4==3)) if sp==2 else 0
    points=[]
    h=np.zeros_like(base)
    for j in range(max(count,1)):
        a=float(g.uniform(0,2*np.pi))
        w=pattern(f,a,g)
        if not j:
            template=w
        if count:
            while True:
                y,x=g.uniform(-64,64,2)
                if not points or np.hypot(y-points[0][0],x-points[0][1])>=55:
                    break
            points.append([float(y),float(x),a])
            h+=g.choice([-1,1])*ifft2(fft2(w)*np.exp(-2j*np.pi*(y*Yf+x*Xf))).real
    if count:
        h*=amp/abs(h).max()
    gt=base+h
    assert gt.min()>0 and gt.max()<1
    ph=g.uniform(0,2*np.pi,3)
    raw,clean=opt.forward_sim_stack(gt,OTF,ph,modulation=.8,photons=900,rng=g)
    z=raw.reshape(9,128,128).astype('f')
    m=dict(i=i,split=sp,f=f,amp=amp,bg=bg,points=points,sha=hashlib.sha256(z.tobytes()).hexdigest())
    if count:
        ref=opt.forward_sim_stack(base,OTF,ph)[1]
        m.update(dc=float(np.linalg.norm((ref-clean).mean(1))/np.linalg.norm(ref.mean(1))),
                 bh=float(450*np.sum((np.sqrt(clean-.04)-np.sqrt(ref-.04))**2)))
        assert m['dc']<1e-6
    return m,z,gt,h,ph,template


Yf,Xf=np.meshgrid(np.fft.fftfreq(256),np.fft.fftfreq(256),indexing='ij')


def maps(samples,nets,ks):
    meta,z,gt,h,ph,t=zip(*samples)
    classic=np.array([classical_reconstruct_256(r.reshape(3,3,128,128),OTF,p) for r,p in zip(z,ph)])
    out={'DC':classic[:,0],'SIM':classic[:,1]}
    wf=[b.compute_arm_hr_feature('full9',r).mean(0) for r in z]
    metrics=[[] for _ in samples]
    def register(i,y):
        for a,m in zip(metrics,metrics_for(i,meta[0]['split'],meta[0]['i'],y,gt,wf)):
            a.append(m)
    for n,keys in ids.items():
        x=features(n,z)
        total=0
        for i in keys:
            u=outputs(n,x,i,nets[i],ks[i])
            register(i,u[:,6])
            total=total+u
        for j,k in enumerate(stages):
            if k not in ['linear','relu']:
                out[n+'_'+k]=total[:,j]/3
    for n,keys in extra.items():
        if n=='Full9':
            inp=torch.from_numpy(np.stack([np.concatenate([b.compute_arm_hr_feature('full9',r),psf]).astype('f') for r in z])).to('cuda',memory_format=torch.channels_last)
        else:
            inp=x
            assert list(ids)[-1]=='Aniso'
        total=0
        for i in keys:
            y=nets[i](inp)[:,0].clip(0,1).cpu().numpy()
            register(i,y)
            total=total+y
        out[n]=total/3
    return out,metrics


def spectral(P):
    count=np.bincount(rings.ravel())
    ring=np.bincount(rings.ravel(),weights=P.ravel())/np.maximum(1,count)
    maps=[np.ones_like(P),ring[rings],gaussian_filter(P,2,mode='wrap'),
          np.array([P[(sub==i)&band].mean() for i in range(3)])[sub]]
    return [band/np.sqrt(np.maximum(x,x[band].mean()*1e-4)) for x in maps]


def peak(y):
    v=y[crop]
    a,b=np.unravel_index(v.argmax(),v.shape)
    mask=(Y[crop]+96-a)**2+(X[crop]+96-b)**2>24**2
    c,d=np.unravel_index(np.where(mask,v,-np.inf).argmax(),v.shape)
    return [float(v[a,b]),int(a-96),int(b-96),float(v[c,d]),int(c-96),int(d-96)]


def scan(images,filters,tmp,target):
    z=fft2(images)
    maps=[ifft2(z*w).real for w in filters]
    energies=[uniform_filter(v*v,size=(1,13,13),mode='wrap') for v in maps]
    template=fft2(tmp)*filters[2]
    scale=np.sqrt((abs(template)**2).sum((1,2),keepdims=True))
    cor=abs(ifft2(z*filters[2]*np.conj(template)/scale))
    energies.append(np.fft.fftshift(cor,axes=(1,2)))
    res=[]
    for i,t in enumerate(target):
        a=maps[0][i][crop].ravel()
        b0=t[crop].ravel()
        c=float(a@b0/(np.linalg.norm(a)*np.linalg.norm(b0)+1e-18))
        res.append(dict(c=c,peaks=[peak(v[i]) for v in energies]))
    return res


@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    man=load(root.parent/'c44_oe_bridge/manifest.json')['models']
    ext={i:man[str(i)]['sha'] for i in extra['Full9']}
    for entry in load(root.parent/'c50_classic_aniso/three_seed_summary.json')['pairs']:
        w=entry['weights'][1]
        ext[w['run']]=w['sha256']
    for i in sum(extra.values(),[]):
        assert digest(source(i)[1])==ext[i]
        nets[i]=model(i)
    probes=root/'probecontrol01/probes.json'
    ks=kernels(load(probes))
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,extra=ext,ids=ids,others=extra,
         plan=digest(PROJECT_ROOT/'report/2026-12-31_IE_phase2_plan.md'),probe=digest(probes),methods=methods))
    metrics=[]
    def analyze(sp,k,data,out,mets):
        rows=[dict(meta=x[0],metrics=m,results={}) for x,m in zip(data,mets)]
        for key,val in out.items():
            for row,sc in zip(rows,scan(val,filters[key],np.stack([a[5] for a in data]),[a[3] for a in data])):
                row['results'][key]=sc
        save(p/f'b{sp}_{k:03}.json',rows)
        return rows
    power={}
    cache=[]
    for sp,N in enumerate([96,96,144]):
        for k in range(0,N,6):
            data=[make(sp,i) for i in range(k,k+6)]
            out,mets=maps(data,nets,ks)
            metrics.extend(sum(mets,[]))
            if sp==0:
                for key,y in out.items():
                    power[key]=power.get(key,0)+(abs(fft2(y))**2).sum(0,dtype=float)/N
                cache.append((k,data,out,mets))
            else:
                assert digest(p/'thresholds.json')==lock
                analyze(sp,k,data,out,mets)
            print(sp,k+6,round(time.time()-start,1),flush=True)
        if sp==0:
            filters={key:spectral(x) for key,x in power.items()}
            rows=sum([analyze(0,*entry) for entry in cache],[])
            save(p/'thresholds.json',{key:[sorted(row['results'][key]['peaks'][m][0] for row in rows)[-9]
                                      for m in range(5)] for key in filters})
            lock=digest(p/'thresholds.json')
            save(p/'lock.json',dict(sha=lock,psd={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in power.items()}))
            cache.clear()
    assert len(metrics)==4032
    record(p,metrics,nets,start)


if __name__=='__main__':
    main(sys.argv[1])
