"""IE01/03 paired synthetic screen. Unique output directory per attempt."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import json,time,sys,hashlib
from audit_c54_response import K,OTF,MASK,opt,private,two
from audit_c44_bridge import AR,OUT,b,c,model,source,digest,load,w,torch,np,Path,PROJECT_ROOT
from scipy.ndimage import gaussian_filter
from db import sim_experiment_db as db

runs={'Two':[138,141,142],'Aniso':[173,195,197]}
actions=['base','axis0','axis1','axis2','truth']
root=AR/'innovation_ie'
Y,X=np.indices((256,256))-128
f=np.fft.fftfreq(256)
rad=np.hypot(f[:,None],f)
band=(rad>=.225)&(rad<=.285)


def save(p,x):
    with p.open('x',encoding='utf8') as h:
        json.dump(x,h,allow_nan=False)


def pair(j,r):
    g=np.random.default_rng([73101,j])
    v=gaussian_filter(g.normal(size=X.shape),1.25,mode='wrap')
    base=.5+.30*np.tanh(v/v.std())
    angle=np.arctan2(*K[j%3])+g.uniform(-.10,.10)
    u=Y*np.sin(angle)+X*np.cos(angle)
    t=Y*np.cos(angle)-X*np.sin(angle)
    arg=2*np.pi*g.uniform(.24,.265)*u+g.uniform(0,2*np.pi)
    if j//6==1:
        n=gaussian_filter(g.normal(size=X.shape),4)
        arg+=1.5*n/n.std()
    if j//6==2:
        arg+=.0015*t*t
    wave=np.exp(-(X*X+Y*Y)/(2*38**2))*np.cos(arg)
    h=np.fft.ifft2(np.fft.fft2(wave)*band).real
    h*=.18/np.abs(h).max()
    if r:
        h=np.roll(np.rot90(h),1,axis=0)
    return [base+h,base-h],g.uniform(0,2*np.pi,3)


def inputs(j,r):
    xs,ph=pair(j,r)
    assert min(x.min() for x in xs)>0 and max(x.max() for x in xs)<1
    clean=np.array([opt.forward_sim_stack(x,OTF,ph)[1] for x in xs])
    mu=(clean-.04)*900
    dc=mu.sum(2)
    # Equal prior optimal accuracy bounds via Poisson Bhattacharyya coefficient.
    def d(z):
        return float(.5*np.sum((np.sqrt(z[0])-np.sqrt(z[1]))**2))
    checks=dict(dc_rel=float(np.linalg.norm(dc[0]-dc[1])/np.linalg.norm(dc[0])),
                dc_upper=float(.5+.5*np.sqrt(-np.expm1(-2*d(dc)))),
                full_lower=1-.5*np.exp(-d(mu)),ph=ph.tolist())
    raw=np.random.default_rng([73102,j,r]).poisson(mu)/900+.04
    return xs,raw.reshape(2,9,128,128).astype('f'),checks


def bank(raw):
    seen=[]
    def est(*args,**kw):
        ret=b._blind_estimate_direction(*args,**kw)
        seen.append(ret)
        return ret
    native=private(b.sim_demod_generic,_blind_estimate_direction=est)(raw)
    k=np.stack([v[0] for v in seen])
    assert k.shape==(3,2)
    ks=[k]
    for i in range(3):
        a=k.copy()
        a[i]=K[i]
        ks.append(a)
    return ks+[K],native,dict(k=k.tolist(),coherence=[float(v[2]) for v in seen],
        offset_bins=((k-b.DEFAULT_CARRIERS_CYC_PER_HR)*256).tolist())


def score(z,t):
    z=z.astype(float)[MASK]
    t=t[MASK]
    e=np.sum(t*t)
    a=np.sum(z*t)/e
    return [float(np.sum((z-t)**2)/e),float(a),float(np.sum((z-a*t)**2)/e)]


@torch.inference_mode()
def main(tag):
    assert tag.isalnum()
    out=root/tag
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    assert torch.cuda.is_bf16_supported()
    man=load(OUT/'manifest.json')['models']
    hashes={i:digest(source(i)[1]) for ids in runs.values() for i in ids}
    assert all(h==man[str(i)]['sha'] for i,h in hashes.items())
    schedule=[(j,r) for j in range(18) for r in range(2)]
    assert len(schedule)*2*5*6==2160
    save(out/'protocol.json',dict(script=digest(Path(__file__)),weights=hashes,runs=runs,
        K=K.tolist(),schedule=schedule,seeds=[42,123,2026],actions=actions,
        score=['L','gain','orthogonal'],prior=np.asarray(b.DEFAULT_CARRIERS_CYC_PER_HR).tolist(),
        device=torch.cuda.get_device_name(),torch=torch.__version__))
    (out/'schedule.csv').write_text('j,rotation,object,action,run\n'+''.join(
        f'{j},{r},{s},{a},{i}\n' for j,r in schedule for s in ['plus','minus']
        for a in actions for i in hashes),encoding='utf8')
    start=time.time()
    data=[inputs(*key) for key in schedule]
    save(out/'gate.json',[q for _,_,q in data])
    assert all(q['dc_rel']<=1e-6 and q['dc_upper']<.60 and q['full_lower']>.80 for _,_,q in data)
    print('measurement PASS',flush=True)
    nets={n:[model(i) for i in ids] for n,ids in runs.items()}
    psf=b.make_psf_channel(256,256)
    rows=[]
    metrics=[]
    for (j,r),(xs,raws,_) in zip(schedule,data):
        banks=[bank(raw) for raw in raws]
        wf=[c.align_raw_stack_to_size(c.norm_raw_01(raw),256,256).mean(0) for raw in raws]
        t=xs[0]-xs[1]
        record=dict(j=j,r=r,estimate=[v[2] for v in banks],dc=score(wf[0]-wf[1],t),
            raw_sha=hashlib.sha256(raws.tobytes()).hexdigest())
        for name,ms in nets.items():
            feats=[]
            for raw,(ks,native,_) in zip(raws,banks):
                for a,k in enumerate(ks):
                    ft=two(raw,k,0,0.) if name=='Two' else c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k)
                    if name=='Two' and not a:
                        np.testing.assert_allclose(ft[0],native,atol=1e-5)
                    feats.append(np.concatenate((ft,psf)).astype('f'))
            inp=torch.from_numpy(np.stack(feats)).to('cuda',memory_format=torch.channels_last)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                preds=torch.stack([m(inp)[:,0] for m in ms]).float().clamp(0,1).cpu().numpy()
            record[name]=[]
            for rid,p in zip(runs[name],preds):
                record[name].append([score(p[a]-p[a+5],t) for a in range(5)])
                for idx,y in enumerate(p):
                    s=idx//5
                    gt=xs[s].astype('f')
                    ps,ss=c.compute_psnr_ssim(y,gt)
                    err=np.sqrt(np.mean((y-gt)**2)/np.mean(gt**2))
                    rs=w.compute_squirrel_rse_and_r2(y,wf[s],psf_sigma_px=2.)[0]
                    metrics.append((rid,f'{j}_{r}_{s}_{actions[idx%5]}',float(ps),float(ss),float(err),float(rs)))
        rows.append(record)
        save(out/f'pair{j:02}_{r}.json',record)
        print(j,r,round(time.time()-start,1),flush=True)
    assert len(metrics)==2160 and np.isfinite([m[2:] for m in metrics]).all()
    save(out/'metrics.json',metrics)
    path=out/'ie.db'
    db.init_sim_db(db_path=path)
    ids={i:db.log_sim_run(f'IE03_{i}',task_tag='Task4',loss_config=f'run_type=eval_only;R221={i};IE03={tag}',
        ckpt_path=str(source(i)[1].relative_to(PROJECT_ROOT)),db_path=path) for i in hashes}
    for i,key,p,s,e,rs in metrics:
        db.log_sim_metric(ids[i],key,p,s,model_nrmse=e,squirrel_rse=rs,eval_split='IE03_dev',db_path=path)
    save(out/'complete.json',dict(ids=ids,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))
    print('DONE',ids)


if __name__=='__main__':
    main(sys.argv[1])
