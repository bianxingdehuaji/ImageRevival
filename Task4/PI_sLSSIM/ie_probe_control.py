"""Probe capacity controls on original noise, repeat and null. Cross-fit null power."""
import ie_probe as m
from ie_probe import (torch,root,save,load,Path,digest,source,model,inputs,K,OTF,opt,psf,
                      c,b,w,two,np,time,groups,db,PROJECT_ROOT,MASK,sys,hashlib,
                      setup,features,ids,record,metrics_for,fit,evaluate,F,alpha)

stages=['front3','input3','front9','input1','rg5','linear','relu','pre9','out9']


def gram(h,t,k=1):
    z=h[::2]-h[1::2]
    side=60+k//2
    z=z[:,:,128-side:129+side,128-side:129+side].contiguous()
    patch=F.unfold(z,k)[:,:,m.mask[68:189,68:189].reshape(-1)].double()
    x=torch.cat([patch,t.expand(len(z),1,-1)],1)
    return (x@x.transpose(1,2)).cpu().numpy()


def cross(allstats,keys):
    rows=[]
    for i in keys:
        for k,name in enumerate(stages):
            z=np.stack([x[i][k] for x in allstats])
            for family in range(3):
                test=np.arange(36)//12==family
                u=fit(z[~test,0].sum(0))
                def power(v):
                    return np.mean([evaluate(q,v)[2] for q in z[~test,2]])
                v=np.zeros_like(u)
                v[len(v)//2]=1
                native=np.array([s[i][-1][2] for s in allstats])
                w=np.zeros(native.shape[-1]-1)
                w[len(w)//2]=1
                threshold=np.mean([evaluate(q,w)[2] for q in native[~test]])
                s=np.sqrt(threshold/power(u))
                for j in np.where(test)[0]:
                    rows.append(dict(run=i,stage=name,index=int(j),scale=s,
                        scores=[evaluate(q,u) for q in z[j]],matched=[evaluate(q,u*s) for q in z[j]],
                        native=[evaluate(q,w) for q in allstats[j][i][-1]],
                        weights=u.tolist() if j%12==0 else None))
    return rows


@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,ids=ids,alpha=alpha,
        stages=stages,modes=['obs','repeat','null'],split='leave family out; fit obs; calibrate on train null',
        metric=['gain','cosine','power','L'],count=1296))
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
            stack=np.concatenate([raw,draw(clean,73103),draw(np.broadcast_to(clean.mean(0),raw.shape),73104)]).astype('f')
            targets=xs*2+[sum(xs)/2]*2
            wf=[b.compute_arm_hr_feature('full9',z).mean(0) for z in stack]
            t=torch.as_tensor((xs[0]-xs[1])[MASK],device='cuda',dtype=torch.float64)
            row={}
            for n,keys in ids.items():
                x=features(n,stack)
                xi=x[:,:1] if n=='Two' else x[:,:9]
                front=xi if n=='Two' else xi[:,3:6].sum(1,keepdim=True)
                a=[gram(front,t,3),gram(xi,t,3),gram(front,t,9),gram(xi,t)]
                for i in keys:
                    net=nets[i]
                    h=net.head(x)
                    v=net.body[:-1](h)
                    lin=net.tail[0](h+net.body[-1](v))
                    rel=lin.relu()
                    pre=net.tail[2](rel)
                    y=pre.clip(0,1)
                    row[i]=a+[gram(v,t),gram(lin,t),gram(rel,t),gram(pre,t,9),gram(y,t,9)]
                    metrics.extend(metrics_for(i,j,r,y[:,0].cpu().numpy(),targets,wf))
            stats.append(row)
            save(p/f'pair{j:02}_{r}.json',dict(metrics=metrics[-36:]))
            print(j,r,round(time.time()-start,1),flush=True)
    save(p/'probes.json',cross(stats,nets))
    assert len(metrics)==1296
    record(p,metrics,nets,start)


if __name__=='__main__':
    main(sys.argv[1])
