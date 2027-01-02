"""Paired low-frequency positive control. All 18 bases x 2 orientations, clean."""
from ie_trace import (torch,root,save,load,Path,digest,source,model,K,OTF,opt,psf,
                      c,b,w,two,np,time,groups,db,PROJECT_ROOT,MASK,sys,measures)
from ie_axis_dev import pair,Y,X,rad,gaussian_filter


def low(j,r):
    xs,ph=pair(j,r)
    base=sum(xs)/2
    high=(xs[0]-xs[1])/2
    g=np.random.default_rng([73101,j])
    g.normal(size=X.shape)
    angle=np.arctan2(*K[j%3])+g.uniform(-.10,.10)
    u=Y*np.sin(angle)+X*np.cos(angle)
    t=Y*np.cos(angle)-X*np.sin(angle)
    arg=2*np.pi*(g.uniform(.24,.265)-.17)*u+g.uniform(0,2*np.pi)
    if j//6==1:
        n=gaussian_filter(g.normal(size=X.shape),4)
        arg+=1.5*n/n.std()
    if j//6==2:
        arg+=.0015*t*t
    np.testing.assert_array_equal(g.uniform(0,2*np.pi,3),ph)
    wave=np.exp(-(X*X+Y*Y)/(2*38**2))*np.cos(arg)
    h=np.fft.ifft2(np.fft.fft2(wave)*((rad>=.055)&(rad<=.115))).real
    if r:
        h=np.roll(np.rot90(h),1,axis=0)
    h*=np.sqrt(np.sum(high[MASK]**2)/np.sum(h[MASK]**2))
    assert np.all(base>=np.abs(h)) and np.all(base+np.abs(h)<=1)
    return [base+h,base-h],ph


@torch.inference_mode()
def main(tag):
    assert tag.isalnum() and tag.startswith('low')
    p=root/tag
    p.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.time()
    hashes=load(root/'dev01'/'protocol.json')['weights']
    assert all(digest(source(int(i))[1])==h for i,h in hashes.items())
    nets={int(i):model(int(i)) for i in hashes}
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,mode='clean',
          freq_shift=-.17,band=[.055,.115],columns=['gain','cosine','power','L']))
    metrics=[]
    data=[low(j,r) for j in range(18) for r in range(2)]
    for idx,(xs,ph) in enumerate(data):
        j,r=divmod(idx,2)
        stack=np.stack([opt.forward_sim_stack(x,OTF,ph)[1] for x in xs]).reshape(2,9,128,128).astype('f')
        t=xs[0]-xs[1]
        wf=[b.compute_arm_hr_feature('full9',z).mean(0) for z in stack]
        row=dict(j=j,r=r,net={},metrics=[])
        for n in ['Two','Aniso']:
            feats=[two(z,K,0,0.) if n=='Two' else c.compute_aniso_diff_wiener_9ch(z,known_carriers_cyc_hr=K) for z in stack]
            diff=feats[0]-feats[1]
            row[n]=measures(diff[0] if n=='Two' else diff[3:6].sum(0),t)
            inp=torch.from_numpy(np.stack([np.concatenate((z,psf)).astype('f') for z in feats])).to('cuda',memory_format=torch.channels_last)
            for i in groups[n]:
                preds=nets[i](inp)[:,0].clip(0,1).cpu().numpy()
                row['net'][i]=measures(preds[0]-preds[1],t)
                for h,y in enumerate(preds):
                    gt=xs[h].astype('f')
                    ps,ss=c.compute_psnr_ssim(y,gt)
                    rs=w.compute_squirrel_rse_and_r2(y,wf[h],psf_sigma_px=2.)[0]
                    row['metrics'].append([i,f'{j}_{r}_{h}',float(ps),float(ss),
                          float(np.sqrt(np.mean((y-gt)**2)/np.mean(gt**2))),float(rs)])
        save(p/f'p{j:02}_{r}.json',row)
        metrics.extend(row['metrics'])
        print(j,r,round(time.time()-start,1),flush=True)
    assert len(metrics)==432
    dest=p/'low.db'
    db.init_sim_db(db_path=dest)
    ids={i:db.log_sim_run(f'Low_{i}',task_tag='Task4',loss_config=f'run_type=eval_only;R221={i};IE01={tag}',
        ckpt_path=str(source(i)[1].relative_to(PROJECT_ROOT)),db_path=dest) for i in nets}
    for i,key,pn,s,e,rs in metrics:
        db.log_sim_metric(ids[i],key,pn,s,model_nrmse=e,squirrel_rse=rs,eval_split='IE01_low',db_path=dest)
    save(p/'complete.json',dict(ids=ids,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    main(sys.argv[1])
