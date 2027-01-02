"""P0-C independent matched-distance scenes."""
from ie_compete import *
def matched(bg,i):
    _,gt,t,row=scene(bg,i)
    _,_,_,ph,_=h.newscene(bg,3,20000+i)
    def render():
        return e.forward(e.gpu(gt),e.gpu(np.tile(ph,(6,1))),.8)
    z=render()
    base=z[::2]
    change=z[1::2]-base
    def distance(v):
        return 450*((base+v[:,None,None,None,None]*change).sqrt()-base.sqrt()).square().sum((1,2,3,4))
    lo=e.gpu(np.full(3,.95));hi=e.gpu(np.full(3,1.05))
    ref=distance(torch.ones_like(lo))[0]
    assert (distance(lo)<ref).all() and (distance(hi)>ref).all()
    for _ in range(36):
        mid=(lo+hi)/2
        lt=distance(mid)<ref
        lo,hi=torch.where(lt,mid,lo),torch.where(lt,hi,mid)
    scale=((lo+hi)/2).cpu().numpy()
    scale[0]=1.
    gt[1::2]=gt[::2]+scale[:,None,None]*t
    assert gt.min()>0 and gt.max()<1
    raw=render()
    d=450*(raw[1::2].sqrt()-raw[::2].sqrt()).square().sum((1,2,3,4))
    assert float((d/ref-1).abs().max())<1e-8
    row.update(scale=scale.tolist(),matched=d.tolist())
    return (raw.cpu().numpy()+.04).astype('f').reshape(6,9,128,128),gt,t,row
@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    nets={i:nets[i] for i in (138,173)}
    h.init()
    cv2.setNumThreads(1)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),parent=digest(Path(__file__).with_name('ie_compete.py')),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_compete_match.md'),weights={i:hashes[str(i)] for i in nets}))
    metrics=[]
    with ThreadPoolExecutor(5) as pool:
        for bg in range(4):
            rows=[]
            for i in range(16,24):
                raw,gt,t,row=matched(bg,i)
                wf,tf,af=zip(*pool.map(prepare,raw))
                row.update(sha=hashlib.sha256(raw.tobytes()).hexdigest(),runs={})
                for rid,ft in [(138,tf),(173,af)]:
                    x=torch.as_tensor(np.stack([np.concatenate([w,psf]) for w in ft]),device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                    y=nets[rid](x)[:,0].clip(0,1).cpu().numpy()
                    row['runs'][rid]=[float(((a-b0)*t).sum()/(t*t).sum()) for a,b0 in zip(y[1::2],y[::2])]
                    metrics.extend(metrics_for(rid,bg,i,y,gt,wf))
                rows.append(row)
            save(p/f'bg{bg}.json',rows)
            print(bg,round(time.time()-start),flush=True)
    record(p,metrics,nets,start)
if __name__=='__main__':main(sys.argv[1])
