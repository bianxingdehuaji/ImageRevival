"""D9 only: pairwise known-position Poisson distance control."""
import ie_hold as h
from ie_hold import e,np,torch,root,digest,save,time,sys,json,Path,PROJECT_ROOT
@torch.inference_mode()
def main(tag):
    h.init()
    t=time.time()
    parent=root/'contexthold01'
    assert tag.isalnum() and tag.startswith('context')
    p=root/tag
    p.mkdir(exist_ok=False)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),lock=digest(parent/'lock.json'),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_D9_control.md')))
    for b in range(4):
        rr=json.loads((parent/f'test{b}.json').read_text())
        result=[]
        for c in range(4):
            photons=[450,900][c%2]
            m=[.4,.8][c//2]
            for i in range(0,192,8):
                base,old,u,ph,xy=map(np.array,zip(*(h.newscene(b,c,j) for j in range(i,i+8))))
                clean=e.forward(e.gpu(np.concatenate([base,base+old,base+u])),e.gpu(np.tile(ph,(3,1))),m)
                r=clean[:8].repeat(2,1,1,1,1)
                delta=clean[8:]-r
                def distance(a):
                    return ((r+delta*a).sqrt()-r.sqrt()).square().sum((1,2,3,4),keepdim=True)*photons/2
                raw=distance(1).view(2,8)
                assert np.allclose(raw.cpu().numpy().T,[r0[4] for r0 in rr[c*192+i:c*192+i+8]])
                goal=raw.min(0).values.repeat(2)[:,None,None,None,None]
                lo=torch.zeros_like(goal)
                hi=torch.ones_like(goal)
                for _ in range(24):
                    mid=(hi+lo)/2
                    ok=distance(mid)<=goal
                    lo=torch.where(ok,mid,lo)
                    hi=torch.where(ok,hi,mid)
                rel=float((distance(lo)/goal-1).abs().max())
                assert rel<1e-5
                g=torch.Generator(device='cuda').manual_seed(771010000+b*10000+c*1000+i)
                z=torch.poisson((r+delta*lo)*photons,generator=g)/photons
                val=torch.stack([h.score(x) for x in z.chunk(2)],1).tolist()
                for j in range(8):
                    result.append([b,c,i+j,xy[j].tolist(),float(goal[j].item()),lo.reshape(2,-1)[:,j].tolist(),val[j],rel])
        save(p/f'equal{b}.json',result)
        print(b,round(time.time()-t,1),flush=True)
    save(p/'complete.json',dict(seconds=time.time()-t,files=[digest(p/f'equal{b}.json') for b in range(4)]))
if __name__=='__main__':
    main(sys.argv[1])
