"""Single-stack variance controls. Reuse locked physics from ie_bg_factor."""
import ie_bg_factor as e
from ie_bg_factor import torch,np,avg,sys,Path,digest,save,root,time,PROJECT_ROOT
def detector(z):
    a=e.ac(z)
    u=torch.fft.fft2(a)
    def smooth(v):
        return avg(v.reshape(-1,128,128),5).reshape(v.shape)
    ps=smooth(u.abs().square()*e.mask)/smooth(e.mask).clamp_min(.04)
    w=torch.fft.ifft2(u*e.mask/ps.clamp_min(1e-16).sqrt())
    dc=avg(z.mean((1,2)),7).clamp_min(.01)
    raw=a.abs().square().sum(1)
    white=w.abs().square().sum(1)
    def score(t,k=7):
        s=avg(t,k)[:,16:112,16:112]
        return s/s.mean((1,2),keepdim=True).clamp_min(1e-20)
    values=torch.stack([score(raw),score(raw/dc),score(white),score(white/dc),score(white/dc,5)],1).flatten(2)
    peak,idx=values.max(-1)
    return a,torch.stack([peak,(idx//96-48)*2+.5,(idx%96-48)*2+.5],-1)

@torch.inference_mode()
def main(tag):
    assert tag.isalnum() and tag.startswith('context')
    t=time.time()
    e.prepare()
    e.detector=detector
    p=root/tag
    p.mkdir(exist_ok=False)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),physics=digest(Path(e.__file__)),
        plan=digest(PROJECT_ROOT/'report/2026-12-31_IE_bg_followup.md'),names=['global','dc','white','both','small'],
        K=e.K.tolist(),batch=16,torch=torch.__version__,gpu=torch.cuda.get_device_name(),stream=76301))
    cal=[r for b in range(2) for i in range(0,128,16) for r in e.block(76301,b,i,16,True)]
    assert len(cal)==1024
    save(p/'cal.json',cal)
    cuts=np.sort(np.array([r['neg'] for r in cal])[:,:,0],0)[-102]
    save(p/'lock.json',dict(cal=digest(p/'cal.json'),cuts=cuts.tolist()))
    lock=digest(p/'lock.json')
    print('locked',cuts,flush=True)
    for b in range(4):
        assert digest(p/'lock.json')==lock
        rows=[r for i in range(0,128,16) for r in e.block(76302+b,b,i,16,False)]
        assert len(rows)==768
        save(p/f'test{b}.json',rows)
        print(b,round(time.time()-t,2),flush=True)
    save(p/'complete.json',dict(seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),lock=lock,
         files=[digest(p/f'test{b}.json') for b in range(4)]))
if __name__=='__main__':
    main(sys.argv[1])
