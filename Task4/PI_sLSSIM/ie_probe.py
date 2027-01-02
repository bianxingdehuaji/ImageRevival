"""Counterfactual paired probes. Frozen models. Only Gram matrices in memory."""
from ie_trace import (torch,root,save,load,Path,digest,source,model,inputs,K,OTF,opt,psf,
                      c,b,w,two,np,time,groups,db,PROJECT_ROOT,MASK,sys,hashlib)
from ie_trace_low import low
import torch.nn.functional as F
ids={n:groups[n] for n in ['Two','Aniso']}
modes=['obs','repeat','clean','null']
stages=['input','head','rg3','rg5','joined','relu','out3','out1']
alpha=.001


def gram(h,t,patch=False):
    z=h[::2]-h[1::2]
    if patch:
        z=F.unfold(z,3,padding=1).view(len(z),9,256,256)
    x=z[:,:,mask].double()
    x=torch.cat([x,t.expand(len(z),1,-1)],1)
    return (x@x.transpose(1,2))


def forward(net,x,t):
    stats=[gram(x[:,:9],t)]
    h=net.head(x)
    stats.append(gram(h,t))
    v=h
    for i,g in enumerate(net.body):
        v=g(v)
        if i in [2,4]:
            stats.append(gram(v,t))
    joined=h+v
    stats.append(gram(joined,t))
    act=net.tail[1](net.tail[0](joined))
    stats.append(gram(act,t))
    y=net.tail[2](act).clip(0,1)
    stats.extend([gram(y,t,True),gram(y,t)])
    return [x.cpu().numpy() for x in stats],y[:,0].cpu().numpy()


def fit(q):
    a=q[:-1,:-1]
    return np.linalg.solve(a+alpha*np.trace(a)/len(a)*np.eye(len(a)),q[:-1,-1])


def evaluate(q,u):
    e=q[-1,-1]
    gain=u@q[:-1,-1]/e
    power=u@q[:-1,:-1]@u/e
    return [float(gain),float(gain/np.sqrt(max(power,1e-25))),float(power),float(1-2*gain+power)]


def cross(allstats,keys):
    rows=[]
    for i in keys:
        for k,name in enumerate(stages):
            z=np.stack([x[i][k] for x in allstats])
            for family in range(3):
                test=np.arange(36)//12==family
                for mode in [0,2]:
                    u=fit(z[~test,mode].sum(0))
                    for j in np.where(test)[0]:
                        rows.append(dict(run=i,stage=name,index=int(j),fit=modes[mode],
                            scores=[evaluate(q,u) for q in z[j]],weights=u.tolist() if j%12==0 else None))
    return rows


def setup(tag):
    global mask
    assert tag.isalnum() and tag.startswith(('probe','context'))
    p=root/tag
    p.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    mask=torch.as_tensor(MASK,device='cuda')
    hashes=load(root/'dev01'/'protocol.json')['weights']
    assert all(digest(source(int(i))[1])==h for i,h in hashes.items())
    nets={int(i):model(int(i)) for i in hashes}
    return p,nets,hashes


def record(path,metrics,nets,start):
    dest=path/'eval.db'
    assert np.isfinite([x[2:] for x in metrics]).all()
    db.init_sim_db(db_path=dest)
    keys={i:db.log_sim_run(f'{path.name}_{i}',task_tag='Task4',loss_config=f'run_type=eval_only;R221={i};IE01={path.name}',
        ckpt_path=str(source(i)[1].relative_to(PROJECT_ROOT)),db_path=dest) for i in nets}
    for i,key,pn,s,e,rs in metrics:
        db.log_sim_metric(keys[i],key,pn,s,model_nrmse=e,squirrel_rse=rs,eval_split=path.name,db_path=dest)
    save(path/'complete.json',dict(ids=keys,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))


def metrics_for(i,j,r,preds,targets,wf):
    rows=[]
    for h,y in enumerate(preds):
        gt=targets[h].astype('f')
        ps,ss=c.compute_psnr_ssim(y,gt)
        rs=w.compute_squirrel_rse_and_r2(y,wf[h],psf_sigma_px=2.)[0]
        rows.append([i,f'{j}_{r}_{h}',float(ps),float(ss),float(np.sqrt(np.mean((y-gt)**2)/np.mean(gt**2))),float(rs)])
    return rows


def features(n,stack):
    feats=[two(z,K,0,0.) if n=='Two' else c.compute_aniso_diff_wiener_9ch(z,known_carriers_cyc_hr=K) for z in stack]
    return torch.from_numpy(np.stack([np.concatenate((z,psf)).astype('f') for z in feats])).to('cuda',memory_format=torch.channels_last)


@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,ids=ids,alpha=alpha,
        stages=stages,modes=modes,split='leave family out; fit obs or clean; evaluate all four; no bias',
        metric=['gain','cosine','power','L'],count=1728))
    metrics=[]
    stats=[]
    for j in range(18):
        for r in range(2):
            xs,raw,q=inputs(j,r)
            assert hashlib.sha256(raw.tobytes()).hexdigest()==load(root/'dev01'/f'pair{j:02}_{r}.json')['raw_sha']
            ph=np.array(q['ph'])
            clean=np.stack([opt.forward_sim_stack(x,OTF,ph)[1] for x in xs]).reshape(raw.shape)
            def draw(y,seed):
                return np.random.default_rng([seed,j,r]).poisson((y-.04)*900)/900+.04
            stack=np.concatenate([raw,draw(clean,73103),clean,draw(np.broadcast_to(clean.mean(0),raw.shape),73104)]).astype('f')
            targets=xs*3+[sum(xs)/2]*2
            wf=[b.compute_arm_hr_feature('full9',z).mean(0) for z in stack]
            t=torch.as_tensor((xs[0]-xs[1])[MASK],device='cuda',dtype=torch.float64)
            row={}
            for n,keys in ids.items():
                x=features(n,stack)
                for i in keys:
                    row[i],y=forward(nets[i],x,t)
                    metrics.extend(metrics_for(i,j,r,y,targets,wf))
            stats.append(row)
            save(p/f'pair{j:02}_{r}.json',dict(metrics=metrics[-48:],native={i:[evaluate(a,np.ones(1)) for a in row[i][-1]] for i in nets}))
            print(j,r,round(time.time()-start,1),flush=True)
    save(p/'probes.json',cross(stats,nets))
    assert len(metrics)==1728
    record(p,metrics,nets,start)


if __name__=='__main__':
    main(sys.argv[1])
