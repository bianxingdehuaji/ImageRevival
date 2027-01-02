"""IE01 mechanistic trace. No changes to frozen modules."""
from ie_axis_dev import (np,torch,sys,time,Path,PROJECT_ROOT,db,digest,source,root,load,save,
                         inputs,hashlib,K,OTF,MASK,opt,private,b,c,w,model,OUT,f,two)
from Task4.PI_sLSSIM.audit_c24_4_causal_pairs import classical_reconstruct_256
groups={'Two':[138,141,142],'Aniso':[173,195,197],'Full9':[136,152,153]}
shift=np.exp(-1j*np.pi*(f[:,None]+f))
modes=['observed','repeat','clean','null','phase']
psf=b.make_psf_channel(256,256)


def trace(fn,raw,**kw):
    local={}
    def capture(frame,event,arg):
        if frame.f_code is fn.__code__ and event=='return':
            local.update(frame.f_locals)
    prev=sys.getprofile()
    try:
        sys.setprofile(capture)
        y=fn(raw,**kw)
    finally:
        sys.setprofile(prev)
    return y,local


def frontend(raw,ph,force):
    phi=ph+np.pi*K.sum(1)
    est=[]
    def direction(dc,ac,init,otf,**kw):
        i=len(est)
        k,p,h=b._blind_estimate_direction(dc,ac,init,otf,refine_carrier=False)
        est.append(p)
        return k,phi[i] if force else p,h
    def triad(*args,**kwargs):
        ret=c.estimate_triad_carriers_2d(*args,**kwargs)
        est.extend([p for k,p,h in ret])
        return [(k,phi[i] if force else p,h) for i,(k,p,h) in enumerate(ret)]
    rec,l=trace(private(b.sim_demod_generic,DEFAULT_CARRIERS_CYC_PER_HR=K,
                        _blind_estimate_direction=direction),raw)
    an,q=trace(private(c.compute_aniso_diff_wiener_9ch,estimate_triad_carriers_2d=triad),
               raw,known_carriers_cyc_hr=K)
    def recon(h,reg,suffix):
        z=h['num'+suffix]/(h['den'+suffix]+reg**2)
        return [np.fft.ifft2(z*a).real for a in (1,h['apo'])]
    stages={}
    for key,h,reg,suffix in [('T',l,.18,''),('A',q,.04,'_joint')]:
        pre,post=recon(h,reg,suffix)
        stages[key+'_preapo']=pre
        stages[key+'_apo']=post
        stages[key+'_pos']=post.clip(0)
    stages.update(T_in=rec,A_in=q['ws'][2],A_mid=q['ws'][1],A_low=q['ws'][0],
                  A_orient=an[6:].mean(0))
    np.testing.assert_allclose(an[3:6].sum(0),q['ws'][2],atol=2e-7)
    if not force:
        dc,sim=classical_reconstruct_256(raw.reshape(3,3,128,128),OTF,ph)
        stages.update(dc=dc,known=sim)
    ft={'Two':np.repeat(rec[None],9,axis=0),'Aniso':an}
    if not force:
        ft['Full9']=b.compute_arm_hr_feature('full9',raw)
    return stages,ft,np.angle(np.exp(1j*(np.array(est).reshape(2,3)-phi)))


def measures(z,t):
    a=z[MASK].astype(float)
    v=t[MASK]
    e=np.sum(v*v)
    g=np.sum(a*v)/e
    power=np.sum(a*a)/e
    return [float(g),float(g/np.sqrt(max(power,1e-25))),float(power),float(power-2*g+1)]


def differences(frames,t):
    z=np.array(frames,dtype=float).reshape(-1,2,256,256)
    d=z[:,0]-z[:,1]
    ret={m:measures(v,t)+measures(np.fft.ifft2(np.fft.fft2(v)*shift).real,t) for m,v in zip(modes,d)}
    ret['repeat_cross']=float(np.sum(d[0][MASK]*d[1][MASK])/np.sum(t[MASK]**2))
    return ret


def evaluate(j,r,nets):
    xs,raw,check=inputs(j,r)
    ref=load(root/'dev01'/f'pair{j:02}_{r}.json')
    assert hashlib.sha256(raw.tobytes()).hexdigest()==ref['raw_sha']
    ph=np.array(check['ph'])
    t=xs[0]-xs[1]
    mid=sum(xs)/2
    clean=np.array([opt.forward_sim_stack(x,OTF,ph)[1] for x in xs]).reshape(raw.shape)
    def draw(y,seed):
        return np.random.default_rng([seed,j,r]).poisson((y-.04)*900)/900+.04
    stack=np.concatenate([raw,draw(clean,73103),clean,draw(np.broadcast_to(clean.mean(0),raw.shape),73104),raw]).astype('f')
    targets=xs*3+[mid,mid]+xs
    ft={n:[] for n in groups}
    arrays={}
    phases=[]
    for i,z in enumerate(stack):
        stages,features,errors=frontend(z,ph,i>=8)
        if not i:
            np.testing.assert_array_equal(features['Two'],two(z,K,0,0.))
            np.testing.assert_array_equal(features['Aniso'],c.compute_aniso_diff_wiener_9ch(z,known_carriers_cyc_hr=K))
        for n,y in features.items():
            ft[n].append(np.concatenate((y,psf)).astype('f'))
        for n,y in stages.items():
            arrays.setdefault(n,[]).append(y)
        phases.append(errors.tolist())
    out=dict(j=j,r=r,phase_errors=phases,stages={n:differences(y,t) for n,y in arrays.items()},net={},metrics=[])
    wf=[x[:9].mean(0) for x in ft['Full9']]
    wf+=wf[:2]
    for n,ids in groups.items():
        inp=torch.from_numpy(np.stack(ft[n])).to('cuda',memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            preds=torch.stack([nets[i](inp)[:,0] for i in ids]).float().cpu().numpy()
        for k,(i,pre) in enumerate(zip(ids,preds)):
            y=pre.clip(0,1)
            result=dict(before=differences(pre,t),after=differences(y,t),
                neg=float((pre[:2]<=0).mean()),sat=float((pre[:2]>=1).mean()))
            if n!='Full9':
                result['replay_delta']=result['after']['observed'][3]-ref[n][k][4][0]
            out['net'][i]=result
            for h,pred in enumerate(y):
                gt=targets[h].astype('f')
                ps,ss=c.compute_psnr_ssim(pred,gt)
                rs=w.compute_squirrel_rse_and_r2(pred,wf[h],psf_sigma_px=2.)[0]
                out['metrics'].append([i,f'{j}_{r}_{h}',float(ps),float(ss),
                     float(np.sqrt(np.mean((pred-gt)**2)/np.mean(gt**2))),float(rs)])
    return out


@torch.inference_mode()
def main(tag):
    assert tag.startswith('trace') and tag.isalnum()
    path=root/tag
    path.mkdir(exist_ok=False)
    start=time.time()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    man=load(OUT/'manifest.json')['models']
    hashes={i:digest(source(i)[1]) for ids in groups.values() for i in ids}
    assert all(h==man[str(i)]['sha'] for i,h in hashes.items())
    assert load(root/'dev01'/'protocol.json')['script']==digest(Path(__file__).with_name('ie_axis_dev.py'))
    save(path/'protocol.json',dict(groups=groups,hashes=hashes,script=digest(Path(__file__)),modes=modes,
         seeds=[42,123,2026],columns=['gain','cosine','power','L']*2,planned=3024))
    nets={i:model(i) for i in hashes}
    metrics=[]
    for j in range(18):
        for r in range(2):
            row=evaluate(j,r,nets)
            save(path/f'p{j:02}_{r}.json',row)
            metrics.extend(row['metrics'])
            print(j,r,round(time.time()-start,1),flush=True)
    assert len(metrics)==3024 and np.isfinite([x[2:] for x in metrics]).all()
    dest=path/'trace.db'
    db.init_sim_db(db_path=dest)
    ids={i:db.log_sim_run(f'Trace_{i}',task_tag='Task4',loss_config=f'run_type=eval_only;R221={i};IE01={tag}',
        ckpt_path=str(source(i)[1].relative_to(PROJECT_ROOT)),db_path=dest) for i in hashes}
    for i,key,p,s,e,rs in metrics:
        db.log_sim_metric(ids[i],key,p,s,model_nrmse=e,squirrel_rse=rs,eval_split='IE01_dev',db_path=dest)
    save(path/'complete.json',dict(ids=ids,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))
    print('complete',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
