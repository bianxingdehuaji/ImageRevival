"""Independent Poisson replicate diagnostic. No training."""
from ie_internal import *
@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    nets={i:nets[i] for i in (138,173)}
    cv2.setNumThreads(1)
    h.init()
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_cancel_repeat.md'),weights={i:hashes[str(i)] for i in nets}))
    metrics=[]
    with ThreadPoolExecutor(6) as pool:
        for bg in range(4):
            for i in (0,8):
                rows=[]
                base,_,u,ph,xy=map(np.array,zip(*(h.newscene(bg,3,3072+i+j) for j in range(8))))
                gt=np.stack([base,base+u],1)
                assert gt.min()>0 and gt.max()<1
                clean=e.forward(e.gpu(gt.reshape(-1,256,256)),e.gpu(np.repeat(ph,2,0)),.8).reshape(8,2,9,128,128)
                gen=torch.Generator(device='cuda').manual_seed(773030000+1000*bg+i)
                raw=torch.cat([clean,torch.poisson(clean.repeat(1,2,1,1,1)*900,generator=gen)/900],1)
                data=(raw.cpu().numpy()+.04).astype('f')
                jobs=[[pool.submit(prepare,w) for w in a] for a in data]
                for j in range(8):
                    wf,tf,af=zip(*(q.result() for q in jobs[j]))
                    row={}
                    t=e.gpu(u[j]).float()[None,None]
                    for rid,ft in [(138,tf),(173,af)]:
                        net=nets[rid]
                        x=torch.as_tensor(np.stack([np.concatenate([w,psf]) for w in ft]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                        v=net.head(x)
                        a=net.tail[0](v+net.body(v)).relu()
                        last=net.tail[2]
                        y=last(a)
                        if i+j==0:torch.testing.assert_close(net(x),y,rtol=1e-5,atol=1e-5)
                        adj=F.conv_transpose2d(t,last.weight,padding=last.padding)
                        part=((a-a[:1])*adj).sum((-2,-1))/t.square().sum()
                        assert (part.sum(1)-((y-y[:1])*t).sum((1,2,3))/t.square().sum()).abs().max()<1e-4
                        row[rid]=part.tolist()
                        metrics.extend(metrics_for(rid,bg,3072+i+j,y.clip(0,1)[:,0].cpu().numpy(),list(gt[j])*3,wf))
                    rows.append(row)
                save(p/f'{bg}_{i}.json',rows)
                print(bg,i,round(time.time()-start),flush=True)
    record(p,metrics,nets,start)
if __name__=='__main__':main(sys.argv[1])
