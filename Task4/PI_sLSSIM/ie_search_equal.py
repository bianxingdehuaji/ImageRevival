"""Post hoc equal Poisson distance stress test. Only the generator touches truth."""
from ie_search_mismatch import change,prepare,s,e,sys,torch,np,root,save,digest,json,Path,PROJECT_ROOT
@torch.inference_mode()
def main(tag):
    assert tag.isalnum() and tag.startswith('context')
    prepare()
    p=root/tag
    parent=root/'contextorigin01'
    q=root/'contextmismatch01/scores.json'
    data={(r[0],r[1],r[2]):r for r in json.loads(q.read_text())}
    p.mkdir(exist_ok=False)
    save(p/'protocol.json',dict(parent=digest(q),lock=digest(parent/'lock.json'),code=digest(Path(__file__)),
        plan=digest(PROJECT_ROOT/'report/2026-12-31_IE_D56_equal.md')))
    cuts=np.array(json.loads((parent/'lock.json').read_text())['cuts'])
    rows=[]
    for b in range(4):
        for c in range(4):
            m=[.4,.8][c//2]
            photons=[450,900][c%2]
            for i in range(0,42,14):
                idx=1+3*np.arange(i,i+14)
                base,h,ph,xy=map(np.array,zip(*(change(b,c,int(j)) for j in idx)))
                old=np.stack([s.scene(76602+b,b,3000*c+int(j))[1] for j in idx])
                ref,u,v=e.forward(e.gpu(np.concatenate([base,base+old,base+h])),e.gpu(np.tile(ph,(3,1))),m).chunk(3)
                r=ref.repeat(2,1,1,1,1)
                delta=torch.cat([u,v])-r
                def dist(t):
                    return ((torch.sqrt(r+delta*t)-torch.sqrt(r))**2).sum((1,2,3,4),keepdim=True)*photons/2
                raw=dist(1).reshape(2,-1)
                assert np.allclose(raw.cpu().numpy().T,[data[b,c,j][3:5] for j in idx])
                goal=raw.min(0).values.repeat(2)[:,None,None,None,None]
                lo=torch.zeros_like(goal)
                hi=torch.ones_like(goal)
                for _ in range(25):
                    mid=(lo+hi)/2
                    ok=dist(mid)<=goal
                    lo=torch.where(ok,mid,lo)
                    hi=torch.where(ok,hi,mid)
                assert float((dist(lo)/goal-1).abs().max())<1e-5
                gen=torch.Generator(device='cuda').manual_seed(769010000+b*10000+c*1000+i)
                z=torch.poisson((r+lo*delta)*photons,generator=gen)/photons
                peaks=s.measure(z).reshape(2,14,3,3)
                for a,j in enumerate(idx):
                    rows.append([b,c,int(j),float(goal[a].item()),lo.reshape(2,-1)[:,a].tolist(),xy[a].tolist(),peaks[:,a].tolist()])
        print(b,flush=True)
    save(p/'scores.json',rows)
    peaks=np.array([x[-1] for x in rows])
    hit=(peaks[:,:,:,0]>cuts)&(np.linalg.norm(peaks[:,:,:,1:]-np.array([x[-2] for x in rows])[:,None,None],axis=-1)<=10)
    print(len(rows),hit.sum(0),np.median([x[3] for x in rows]))
if __name__=='__main__':
    main(sys.argv[1])
