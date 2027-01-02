"""FP32 finite-difference response, same feature-space perturbation energy across frequency."""
from ie_probe import (torch,root,save,load,Path,digest,source,model,inputs,K,OTF,opt,psf,
                      c,b,w,two,np,time,groups,db,PROJECT_ROOT,MASK,sys,hashlib,
                      setup,features,ids,record,metrics_for,low)
from ie_trace import measures


def cases(n):
    return [('natural',1.,1.),('natural',.25,1.),('natural',1.,.25)]+[
        (route,amp,bg) for route in (['shared'] if n=='Two' else ['dc','detail','joint','orient'])
        for amp,bg in [(1.,1.),(.25,1.),(1.,.25)]]


def probes(n,x,ts):
    mid=x.mean(0,keepdim=True)
    dc=mid.mean((2,3),keepdim=True)
    roi=torch.as_tensor(MASK,device='cuda')
    for route,amp,bg in cases(n):
        center=dc+bg*(mid-dc)
        center[:,9:]=mid[:,9:]
        if route=='natural':
            d=(x[:1]-x[1:])*.5*amp
            yield torch.cat((center+d,center-d))
        else:
            z=torch.zeros_like(mid)
            chans={'shared':range(9),'dc':[0,1,2],'detail':[5],'joint':[3],'orient':[6,7,8]}[route]
            z[:,chans]=1/np.sqrt(len(chans))
            t=torch.as_tensor(ts,dtype=torch.float32,device='cuda')
            t=t/t[:,roi].square().mean(1).sqrt()[:,None,None]
            d=z*t[:,None]*.04*amp
            torch.testing.assert_close(d[:,:,roi].square().sum(1).mean(1).sqrt(),d.new_full((2,),.04*amp))
            yield torch.stack((center+d,center-d),1).flatten(0,1)


@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,ids=ids,
        cases={n:cases(n) for n in ids},modes=['high','low'],amplitude=.04,
        metric=['gain','cosine','power','L'],physical=['high','half','weakbg'],count=1296))
    metrics=[]
    for j in range(18):
        for r in range(2):
            xs,raw,q=inputs(j,r)
            base=sum(xs)/2
            d=(xs[0]-xs[1])/2
            bg=.5+.25*(base-.5)
            targets=xs+[base+.5*d,base-.5*d,bg+d,bg-d]
            assert np.min(targets)>=0 and np.max(targets)<=1
            ph=np.array(q['ph'])
            stack=np.stack([opt.forward_sim_stack(x,OTF,ph)[1] for x in targets]).reshape(-1,9,128,128).astype('f')
            lowxs,_=low(j,r)
            ts=np.stack([2*d,lowxs[0]-lowxs[1]])
            wf=[b.compute_arm_hr_feature('full9',z).mean(0) for z in stack]
            row=dict(j=j,r=r,net={},metrics=[])
            for n,keys in ids.items():
                x=features(n,stack)
                front=x[:,0] if n=='Two' else x[:,3:6].sum(1)
                row[n]=[measures(y,t) for y,t in zip((front[::2]-front[1::2]).cpu().numpy(),[2*d,d,2*d])]
                bank=list(probes(n,x[:2],ts))
                inp=torch.cat(bank,0).contiguous(memory_format=torch.channels_last)
                for i in keys:
                    net=nets[i]
                    pred=net(x)[:,0].clip(0,1).cpu().numpy()
                    row['metrics'].extend(metrics_for(i,j,r,pred,targets,wf))
                    vals=torch.cat([net(chunk)[:,0] for chunk in inp.split(8)]).cpu().numpy()
                    np.testing.assert_allclose(vals[:2].clip(0,1),pred[:2],atol=2e-5)
                    parts=[]
                    off=0
                    for (route,amp,bgamp),batch in zip(cases(n),bank):
                        v=vals[off:off+len(batch)]
                        off+=len(batch)
                        truth=[ts[0]*amp] if route=='natural' else [
                            t*(.08*amp/np.sqrt(np.mean(t[MASK]**2))) for t in ts]
                        parts.append([[measures(z,t) for z,t in zip(a[::2]-a[1::2],truth)]
                                      for a in (v,v.clip(0,1))])
                    row['net'][i]=dict(physical=[measures(z,t) for z,t in zip(pred[::2]-pred[1::2],[2*d,d,2*d])],
                        parts=parts)
            save(p/f'pair{j:02}_{r}.json',row)
            metrics.extend(row['metrics'])
            print(j,r,round(time.time()-start,1),flush=True)
    assert len(metrics)==1296
    record(p,metrics,nets,start)


if __name__=='__main__':
    main(sys.argv[1])
