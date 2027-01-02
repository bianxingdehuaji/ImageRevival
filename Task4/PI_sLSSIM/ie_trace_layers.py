"""FP32 paired response. Exact telescoping through residual groups and ReLU secant."""
from ie_trace import (torch,root,save,load,Path,digest,source,model,inputs,K,OTF,opt,psf,
                      c,b,w,two,np,time,groups,db,PROJECT_ROOT,MASK,sys,hashlib)
import torch.nn.functional as F


def inspect(net,x,t):
    # Verify explicit execution against the native forward.
    ref=net(x)
    head=net.head(x)
    def delta(v):
        return v[::2]-v[1::2]
    def conv(layer,z):
        return F.conv2d(z,layer.weight,padding=1)
    def alignment(h):
        z=delta(h)[:,:,mask]
        power=(z*z).sum((1,2))
        dot=(z*t).sum(2)
        return torch.sqrt((dot*dot).sum(1)/(power*energy))
    def gain(z):
        return (z[:,0,mask]*t).sum(1)/energy
    feature=head
    align=[alignment(head)]
    parts=[delta(head)]
    for group in net.body[:-1]:
        new=group(feature)
        parts.append(delta(new)-delta(feature))
        feature=new
        align.append(alignment(feature))
    joined=head+net.body[-1](feature)
    a=net.tail[0](joined)
    u=a.relu()
    y=net.tail[2](u)
    torch.testing.assert_close(y,ref,atol=1e-5,rtol=1e-5)
    align.extend([alignment(joined),alignment(a),alignment(u)])
    gate=torch.where(delta(a)!=0,delta(u)/delta(a),(a[::2]>0).float())
    # Linear sum for this specific pair, with its realized gate fixed.
    def tail(v):
        return conv(net.tail[2],gate*conv(net.tail[0],v))
    split=[tail(parts[0])]+[tail(conv(net.body[-1],z)) for z in parts]
    err=(sum(split)-delta(y)).abs().max().item()
    assert err<1e-4,err
    comp=torch.stack([gain(z) for z in split]+[gain(delta(y)),gain(delta(y.clip(0,1)))],1)
    return dict(err=err,gains=comp.tolist(),alignment=torch.stack(align,1).tolist()),ref[:,0].clip(0,1).cpu().numpy()


@torch.inference_mode()
def main(tag):
    global mask,energy
    assert tag.isalnum() and tag.startswith('layer')
    p=root/tag
    p.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.time()
    mask=torch.as_tensor(MASK,device='cuda')
    hashes=load(root/'dev01'/'protocol.json')['weights']
    assert all(digest(source(int(i))[1])==h for i,h in hashes.items())
    nets={int(i):model(int(i)) for i in hashes}
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,mode=['observed','clean'],
        columns=['skip','body_head','rg1','rg2','rg3','rg4','rg5','pre','post'],
        align=['head','rg1','rg2','rg3','rg4','rg5','joined','tail_linear','relu']))
    metrics=[]
    for j in range(18):
        for r in range(2):
            xs,raw,q=inputs(j,r)
            assert hashlib.sha256(raw.tobytes()).hexdigest()==load(root/'dev01'/f'pair{j:02}_{r}.json')['raw_sha']
            clean=np.stack([opt.forward_sim_stack(x,OTF,np.array(q['ph']))[1] for x in xs]).reshape(raw.shape)
            stack=np.concatenate((raw,clean.astype('f')))
            t=torch.as_tensor((xs[0]-xs[1])[MASK],device='cuda',dtype=torch.float32)
            energy=(t*t).sum()
            wf=[b.compute_arm_hr_feature('full9',z).mean(0) for z in stack]
            row=dict(j=j,r=r,net={},metrics=[])
            for n in ['Two','Aniso']:
                feats=[two(z,K,0,0.) if n=='Two' else c.compute_aniso_diff_wiener_9ch(z,known_carriers_cyc_hr=K) for z in stack]
                inp=torch.from_numpy(np.stack([np.concatenate((z,psf)).astype('f') for z in feats])).to('cuda',memory_format=torch.channels_last)
                for i in groups[n]:
                    row['net'][i],preds=inspect(nets[i],inp,t)
                    for h,y in enumerate(preds):
                        gt=xs[h%2].astype('f')
                        ps,ss=c.compute_psnr_ssim(y,gt)
                        rs=w.compute_squirrel_rse_and_r2(y,wf[h],psf_sigma_px=2.)[0]
                        row['metrics'].append([i,f'{j}_{r}_{h}',float(ps),float(ss),
                              float(np.sqrt(np.mean((y-gt)**2)/np.mean(gt**2))),float(rs)])
            save(p/f'p{j:02}_{r}.json',row)
            metrics.extend(row['metrics'])
            print(j,r,round(time.time()-start,1),flush=True)
    assert len(metrics)==864
    dest=p/'layers.db'
    db.init_sim_db(db_path=dest)
    ids={i:db.log_sim_run(f'Layer_{i}',task_tag='Task4',loss_config=f'run_type=eval_only;R221={i};IE01={tag}',
        ckpt_path=str(source(i)[1].relative_to(PROJECT_ROOT)),db_path=dest) for i in nets}
    for i,key,pn,s,e,rs in metrics:
        db.log_sim_metric(ids[i],key,pn,s,model_nrmse=e,squirrel_rse=rs,eval_split='IE01_layers',db_path=dest)
    save(p/'complete.json',dict(ids=ids,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    main(sys.argv[1])
