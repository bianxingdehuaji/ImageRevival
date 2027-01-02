"""Frozen last-layer paired counterfactuals, no weight changes."""
import ie_probe as m
from ie_probe import (torch,root,save,load,Path,digest,source,inputs,K,OTF,opt,
                      np,time,sys,setup,features,ids,record,metrics_for,F,b)
from ie_trace import measures


@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,ids=ids,
        modes=['repeat','clean','null'],cases=['native','identity','constant','mid','spatial_mean'],
        metric=['gain','cosine','power','L'],count=1296))
    metrics=[]
    for j in range(18):
        for r in range(2):
            xs,_,q=inputs(j,r)
            ph=np.array(q['ph'])
            clean=np.stack([opt.forward_sim_stack(x,OTF,ph)[1] for x in xs]).reshape(2,9,128,128)
            def draw(y,seed):
                return np.random.default_rng([seed,j,r]).poisson((y-.04)*900)/900+.04
            stack=np.concatenate([draw(clean,73103),clean,draw(np.broadcast_to(clean.mean(0),clean.shape),73104)]).astype('f')
            targets=xs*2+[sum(xs)/2]*2
            wf=[b.compute_arm_hr_feature('full9',z).mean(0) for z in stack]
            t=xs[0]-xs[1]
            row={}
            for n,keys in ids.items():
                x=features(n,stack)
                for i in keys:
                    net=nets[i]
                    h=net.head(x)
                    lin=net.tail[0](net.body(h)+h)
                    y=net.tail[2](lin.relu())
                    a,d=lin[::2],lin[1::2]
                    delta=a-d
                    sec=torch.where(delta!=0,(a.relu()-d.relu())/delta,(a>0).float())
                    g=(a+d>0).float()
                    variants=[delta*sec,delta,delta*sec.mean((1,2,3),keepdim=True),delta*g,delta*sec.mean((2,3),keepdim=True)]
                    res=[F.conv2d(v,net.tail[2].weight,padding=1) for v in variants]
                    err=float((res[0]-(y[::2]-y[1::2])).abs().max())
                    assert err<1e-4
                    row[i]=dict(err=err,scores=[[measures(z,t) for z in u[:,0].cpu().numpy()] for u in res],
                                crossing=((a>0)!=(d>0)).float().mean((1,2,3)).tolist())
                    metrics.extend(metrics_for(i,j,r,y[:,0].clip(0,1).cpu().numpy(),targets,wf))
            save(p/f'pair{j:02}_{r}.json',dict(metrics=metrics[-36:],net=row))
            print(j,r,round(time.time()-start,1),flush=True)
    assert len(metrics)==1296
    record(p,metrics,nets,start)


if __name__=='__main__':
    main(sys.argv[1])
