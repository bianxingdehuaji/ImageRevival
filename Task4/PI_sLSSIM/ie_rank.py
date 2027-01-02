"""Task vs reconstruction rankings, negative controls. Only new archive."""
from ie_l23 import *
from ie_probe import db,w
from audit_c44_bridge import GROUP,model,source
from review_c34_frozen import spectrum
from ie_cancel import peaks
netspec={n:rr[0] for n,rr in GROUP.items()}
names=['Demod',*netspec,'coherent','TwoFront','TwoRG','AnisoFront','AnisoRG']
def build(z):
    wf,tf,an=prepare(z)
    mw=c.compute_multi_wiener_9ch(z,known_carriers_cyc_hr=K)
    return wf,dict(Full9=b.compute_arm_hr_feature('full9',z),Two=tf,Aniso=an,Full_MW=mw,MW_no_hf=c.adapt_feature_for_arm('mw_no_hf_retrain',mw))
def scores(x,dc,ker,edge):
    # maps: stack, method, y, x
    n,m=x.shape[:2]
    a=x.flatten(0,1)
    if edge:a=(a-a.mean((-2,-1),keepdim=True))*taper
    en,z,_=maps(a,dc.repeat_interleave(m,0))
    g=s.inv(z.reshape(n,m,256,256)*ker).real.abs()[:,:,32:224,32:224].flatten(0,1)
    g=g/g.square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1e-20)
    def one(v):
        pp=peaks(v)
        return torch.cat([pp,v[:,96,96,None],v.std((-2,-1))[:,None]],1).view(n,m,5)
    return torch.stack([one(en),one(g)],1)
def quality(x,y):
    a,d=x.astype(float),y.astype(float)
    ps,ss=c.compute_psnr_ssim(a,d)
    def cos(f,g):
        return float(np.vdot(f,g).real/max(np.linalg.norm(f)*np.linalg.norm(g),1e-18))
    r=cos(a-a.mean(),d-d.mean())
    return [ps,ss,*[cos(f,g) for f,g in zip(spectrum(a),spectrum(d))],-10*np.log10(max(d.var()*(1-max(r,0)**2),1e-12))]
def evaluate(y,gt,wf):
    return [quality(x,gt)+[float(np.sqrt(np.mean((x-gt)**2)/np.mean(gt**2))),float(w.compute_squirrel_rse_and_r2(x,wf,psf_sigma_px=2.)[0])] for x in y]
def record_rank(p,rows,start):
    dest=p/'eval.db'
    db.init_sim_db(db_path=dest)
    keys={}
    for name in names[:6]:
        rid=netspec.get(name)
        keys[name]=db.log_sim_run(name,task_tag='Task4',loss_config=f'run_type=eval_only;IE={p.name};parent={rid}',ckpt_path=str(source(rid)[1].relative_to(PROJECT_ROOT)) if rid else None,db_path=dest)
    for name,key,v in rows:
        db.log_sim_metric(keys[name],key,v[0],v[1],model_nrmse=v[5],squirrel_rse=v[6],eval_split=p.name,db_path=dest)
    save(p/'complete.json',dict(ids=keys,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))
@torch.inference_mode()
def main(tag):
    global taper
    start=time.time()
    p,_,_=setup(tag)
    h.init()
    cv2.setNumThreads(1)
    man=load(root.parent/'c44_oe_bridge/manifest.json')['models']
    hashes={i:digest(source(i)[1]) for i in netspec.values()}
    assert all(man[str(i)]['sha']==v and man[str(i)]['seed']==42 for i,v in hashes.items())
    nets={n:model(i) for n,i in netspec.items()}
    path=root/'probecontrol01/probes.json'
    ks=kernels(load(path))
    r=torch.arange(256,device='cuda')
    w0=(torch.minimum(r,255-r).clamp_max(32)*np.pi/64).sin().square()
    taper=w0[:,None]*w0[None,:]
    save(p/'protocol.json',dict(script=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_rank_plan.md'),probe=digest(path),hashes=hashes,models=netspec,names=names))
    mets=[]
    cal=[]
    with ThreadPoolExecutor(6) as pool:
        for batch in range(3):
            for bg in range(4):
                for k in range(4):
                    rows=[]
                    for i in range(0,16,4):
                        off=8000+1000*k+16*batch+i
                        base,_,u,ph,xy=map(np.array,zip(*(h.newscene(bg,k,off+j) for j in range(4))))
                        gt=np.stack([base,base+u],1)[:,:2 if batch else 1]
                        assert gt.min()>0 and gt.max()<1
                        n=gt.shape[1]
                        clean=e.forward(e.gpu(gt.reshape(-1,256,256)),e.gpu(np.repeat(ph,n,0)),[.4,.8][k//2]).reshape(4,n,3,3,128,128)
                        gen=torch.Generator(device='cuda').manual_seed(775010000+batch*10000+bg*1000+100*k+i)
                        photons=[450,900][k%2]
                        def noisy(x):return torch.poisson(x*photons,generator=gen)/photons
                        z=noisy(clean)
                        if batch and k==3 and i<8:
                            z=torch.cat([z,clean,noisy(clean[:,:1])],1)
                            gt=np.concatenate([gt,gt,gt[:,:1]],1)
                        raw=z.flatten(0,1)
                        dc=s.intensity(raw)
                        phys=s.physical(raw)
                        data=(raw.cpu().numpy()+.04).astype('f').reshape(-1,9,128,128)
                        jobs=[pool.submit(build,q) for q in data]
                        count=z.shape[1]
                        pending=[]
                        for j in range(4):
                            sl=slice(j*count,(j+1)*count)
                            wf,ft=zip(*(v.result() for v in jobs[sl]))
                            out={'coherent':phys[sl]}
                            for name,rid in netspec.items():
                                x=torch.as_tensor(np.stack([np.concatenate([q[name],psf]) for q in ft]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                                net=nets[name]
                                if name in ('Two','Aniso'):
                                    v=net.head(x)
                                    g=net.body[:-1](v)
                                    y=net.tail(v+net.body[-1](g))
                                    if (batch,bg,k,i,j)==(0,0,0,0,0):torch.testing.assert_close(net(x),y,rtol=1e-5,atol=1e-5)
                                    front=x[:,:1] if name=='Two' else x[:,3:6].sum(1,keepdim=True)
                                    if name=='Two':out['Demod']=front[:,0].clip(0,1)
                                    out[name+'Front']=F.conv2d(front,ks[rid]['front9'],padding=4)[:,0]
                                    out[name+'RG']=F.conv2d(g,ks[rid]['rg5'])[:,0]
                                else:y=net(x)
                                out[name]=y[:,0].clip(0,1)
                            maps0=torch.stack([out[n] for n in names],1)
                            imgs=maps0[:,:6].cpu().numpy()
                            jobs2=[pool.submit(evaluate,a,b0,f) for a,b0,f in zip(imgs,gt[j],wf)]
                            f=torch.fft.fftfreq(256,device='cuda',dtype=torch.float64)
                            phase=f[:,None]*float(xy[j,0])+f[None,:]*float(xy[j,1])
                            template=s.inv(s.fft(e.gpu(u[j]))*torch.exp(2j*np.pi*phase)).real
                            ker=s.fft(torch.fft.ifftshift(template).float()).conj()
                            val=torch.stack([scores(maps0,dc[sl],ker,edge) for edge in [True,False]],1)
                            assert torch.isfinite(val).all()
                            pending.append((dict(i=off+j,xy=xy[j].tolist(),sha=hashlib.sha256(data[sl].tobytes()).hexdigest(),score=val.tolist()),jobs2))
                        for row,jobs2 in pending:
                            row['quality']=[q.result() for q in jobs2]
                            assert np.isfinite(row['quality']).all()
                            if not batch:cal.append(row['score'][0])
                            for stack,v in enumerate(row['quality']):
                                for name,met in zip(names,v):mets.append((name,f"{bg}_{row['i']}_{stack}",met))
                            rows.append(row)
                    save(p/f'{batch}_{bg}_{k}.json',rows)
                    print(batch,bg,k,round(time.time()-start),flush=True)
            if not batch:save(p/'cuts.json',np.sort(np.array(cal)[...,0],0)[-12].tolist())
    record_rank(p,mets,start)
if __name__=='__main__':main(sys.argv[1])
