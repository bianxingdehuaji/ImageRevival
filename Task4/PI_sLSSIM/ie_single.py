"""Single-exposure detection, frozen contrast probes. No retraining."""
from ie_probe import (torch,root,save,load,Path,digest,source,inputs,K,OTF,opt,psf,
                      np,time,sys,setup,features,ids,record,metrics_for,F,b,hashlib)
from ie_axis_dev import X,Y,rad,gaussian_filter,PROJECT_ROOT
from ie_trace import classical_reconstruct_256
from scipy.fft import fft2,ifft2

import json
grid=[(i,j) for i in (-72,-24,24,72) for j in (-72,-24,24,72)]
support=[(.212,.224),(.289,.319),(.215,.320)]
stages=['front','front9','input3','rg5','linear','relu','native','out9']
roi=np.s_[32:224,32:224]
band=(rad>=.211)&(rad<=.321)
counts=[96,96,216]


def shape(fam,d,ang=0.,delta=0.,curve=0.):
    theta=np.arctan2(*K[d])+ang
    u=Y*np.sin(theta)+X*np.cos(theta)
    v=Y*np.cos(theta)-X*np.sin(theta)
    if fam<2:
        wave=np.cos(2*np.pi*((.218,.303)[fam]+delta)*u)*np.exp(-(u*u+v*v)/(2*9**2))
    else:
        s=u-(.023+curve)*v*v
        wave=np.exp(-s*s/(2*.84**2)-v*v/240)*(1-np.exp(-(v-2)**2/6))
    lo,hi=support[fam]
    h=ifft2(fft2(wave)*((rad>=lo)&(rad<=hi))).real
    return h/np.max(abs(h))


def templates():
    bank=np.stack([np.roll(shape(fam,d),loc,(0,1))[roi].ravel() for fam in range(3)
                   for d in range(3) for loc in grid])
    return (bank/np.linalg.norm(bank,axis=1,keepdims=True)).astype('f')


def sample(split,i):
    rng=np.random.default_rng([74211+split,i])
    v=gaussian_filter(rng.normal(size=Y.shape),1.25,mode='wrap')
    v=np.tanh(v/v.std())
    if i%2==0:
        v=ifft2(fft2(v)*(rad<=.19)).real
    base=.5+.30*v/np.max(abs(v))
    ph=rng.uniform(0,2*np.pi,3)
    meta=dict(split=split,index=i,bg=i%2,ph=ph.tolist())
    h=np.zeros_like(base)
    if split==2:
        fam=(i//12)%3
        d=(i//4)%3
        amp=(.07,.16)[(i//2)%2]
        loc=int(rng.integers(len(grid)))
        a=rng.uniform(-.055,.055)
        df=rng.uniform(-.003,.003)
        cv=rng.uniform(-.005,.005)
        pol=int(rng.choice([-1,1]))
        h=amp*pol*np.roll(shape(fam,d,a,df,cv),grid[loc],(0,1))
        meta.update(family=fam,d=d,amp=amp,loc=loc,angle=a,df=df,curve=cv,pol=pol)
    x=base+h
    assert x.min()>.0 and x.max()<1
    raw,clean=opt.forward_sim_stack(x,OTF,ph,modulation=.8,photons=900,rng=rng)
    raw=raw.reshape(9,128,128).astype('f')
    meta['hash']=hashlib.sha256(raw.tobytes()).hexdigest()
    if split==2:
        # Generator check only. Never sent to a reconstruction or detector.
        ref=opt.forward_sim_stack(base,OTF,ph)[1]
        dc=np.linalg.norm((clean-ref).mean(1))/np.linalg.norm(ref.mean(1))
        z=.5*900*np.sum((np.sqrt(clean-.04)-np.sqrt(ref-.04))**2)
        meta.update(dc=float(dc),bh=float(z))
        assert dc<1e-6 and z>0
    return meta,x,h,raw


def kernels(data):
    result={}
    for i in [s for g in ids.values() for s in g]:
        result[i]={}
        for stage in stages:
            if stage in ['front','native']:
                continue
            v=[r['weights'] for r in data if r['run']==i and r['stage']==stage and r['weights'] is not None]
            assert len(v)==3
            k=9 if stage.endswith('9') else 3 if stage=='input3' else 1
            result[i][stage]=torch.tensor(np.mean(v,axis=0),dtype=torch.float32,device='cuda').reshape(1,-1,k,k)
    return result


def outputs(n,x,i,net,k):
    def filt(h,key):
        w=k[key]
        return F.conv2d(h,w,padding=w.shape[2]//2)
    xi=x[:,:1] if n=='Two' else x[:,:9]
    front=xi if n=='Two' else xi[:,3:6].sum(1,keepdim=True)
    h=net.head(x)
    v=net.body[:-1](h)
    linear=net.tail[0](h+net.body[-1](v))
    relu=linear.relu()
    y=net.tail[2](relu).clip(0,1)
    return torch.cat([front,filt(front,'front9'),filt(xi,'input3'),filt(v,'rg5'),
                      filt(linear,'linear'),filt(relu,'relu'),y,filt(y,'out9')],1).cpu().numpy()


def scores(y,bank):
    u=ifft2(fft2(y)*band).real[...,32:224,32:224].reshape(len(y),-1)
    return u@bank.T,u


def store_rows(rows,name,y,bank,truth):
    s,z=scores(y,bank)
    for j,row in enumerate(rows):
        row['det'][name]=s[j].astype(float).tolist()
        if row['meta']['split']==2:
            t=truth[j][roi].ravel()
            dot=np.sum(z[j]*t)
            row['target'][name]=[float(dot/(np.linalg.norm(z[j])*np.linalg.norm(t)+1e-20)),float(dot/np.sum(t*t))]


def batch(split,start,nets,ks,bank):
    meta,gt,truth,stack=zip(*[sample(split,k) for k in range(start,start+6)])
    rows=[dict(meta=a,det={},target={},metrics=[]) for a in meta]
    classic=np.array([classical_reconstruct_256(raw.reshape(3,3,128,128),OTF,np.array(m['ph'])) for m,raw in zip(meta,stack)])
    for k,name in enumerate(['DC','SIM']):
        store_rows(rows,name,classic[:,k],bank,truth)
    wf=[b.compute_arm_hr_feature('full9',z).mean(0) for z in stack]
    for n,keys in ids.items():
        x=features(n,stack)
        for i in keys:
            y=outputs(n,x,i,nets[i],ks[i])
            for l,key in enumerate(stages):
                store_rows(rows,f'{i}_{key}',y[:,l],bank,truth)
            for j,m in enumerate(metrics_for(i,split,start,y[:,6],gt,wf)):
                rows[j]['metrics'].append(m)
    return rows


def reduce_rows(rows):
    ret={}
    for key in ['DC','SIM']:
        ret[key]=np.array([r['det'][key] for r in rows])
    for n,keys in ids.items():
        for stage in stages:
            a=np.array([[r['det'][f'{i}_{stage}'] for r in rows] for i in keys])
            ret[n+'_'+stage]=a.mean(0)
            for i,z in zip(keys,a):
                ret[f'{i}_{stage}']=z
    return ret


@torch.inference_mode()
def main(tag):
    t=time.time()
    p,nets,hashes=setup(tag)
    path=root/'probecontrol01'/'probes.json'
    ks=kernels(load(path))
    bank=templates()
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,probe=digest(path),ids=ids,
        bank=hashlib.sha256(bank.tobytes()).hexdigest(),counts=counts,stages=stages,grid=grid,
        plan=digest(PROJECT_ROOT/'report/2026-12-31_IE_single_protocol.md')))
    metrics=[]
    for split,num in enumerate(counts):
        current=[]
        if split:
            assert digest(p/'thresholds.json')==locked
        for start in range(0,num,6):
            rows=batch(split,start,nets,ks,bank)
            current.extend(rows)
            for row in rows:
                metrics.extend(row['metrics'])
            save(p/f'b{split}_{start:03}.json',rows)
            print(split,start+6,round(time.time()-t,1),flush=True)
        if not split:
            thresholds={k:float(np.sort(abs(v).max(1))[-9]) for k,v in reduce_rows(current).items()}
            save(p/'thresholds.json',thresholds)
            locked=digest(p/'thresholds.json')
            save(p/'lock.json',dict(hash=locked,seconds=time.time()-t))
    assert len(metrics)==2448 and digest(p/'thresholds.json')==locked
    record(p,metrics,nets,t)


if __name__=='__main__':
    main(sys.argv[1])
