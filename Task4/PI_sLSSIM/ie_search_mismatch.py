"""Post hoc morphology challenge on a fixed subset with previous negatives."""
import ie_search as s
from ie_search_origin import prepare
from ie_search import torch,sys,np,root,save,digest,json,Path,PROJECT_ROOT,e,time
from ie_free import X,Y,fft2,ifft2,Xf,Yf,band
def change(b,c,i):
    base,h,ph,xy=s.scene(76602+b,b,3000*c+i)
    if i%3!=2:
        g=np.random.default_rng([76701,b,c,i])
        a=g.uniform(0,2*np.pi)
        u=X*np.cos(a)+Y*np.sin(a)
        v=Y*np.cos(a)-X*np.sin(a)
        if i%3==0:
            freq=[.232,.291][(i//6)%2]
            w=np.exp(-(u*u+v*v)/128)*np.cos(2*np.pi*freq*u+g.uniform(0,2*np.pi))
        else:
            w=np.exp(-u*u/1.2-v*v/110)+np.exp(-v*v/1.2-u*u/110)
        y,x=xy
        h=ifft2(fft2(w)*band*np.exp(-2j*np.pi*(y*Yf+x*Xf))).real
        h*=g.choice([-1,1])*[.08,.17][i%2]/abs(h).max()
    return base,h,ph,xy
@torch.inference_mode()
def main(tag):
    assert tag.isalnum() and tag.startswith('context')
    t=time.time()
    prepare()
    parent=root/'contextorigin01'
    read=lambda f:json.loads((parent/f).read_text())
    assert read('complete.json')['lock']==digest(parent/'lock.json')
    p=root/tag
    p.mkdir(exist_ok=False)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2026-12-31_IE_D56_mismatch.md'),
        lock=digest(parent/'lock.json'),parent=parent.name))
    cuts=np.array(read('lock.json')['cuts'])
    rows=[]
    for b in range(4):
        org={(r['c'],r['i']):r for r in read(f'test{b}.json')}
        for c in range(4):
            m=[.4,.8][c//2]
            n=[450,900][c%2]
            for i in range(0,126,14):
                base,h,ph,xy=map(np.array,zip(*(change(b,c,j) for j in range(i,i+14))))
                old=np.stack([s.scene(76602+b,b,3000*c+j)[1] for j in range(i,i+14)])
                assert (base+h).min()>0 and (base+h).max()<1
                clean=e.forward(e.gpu(np.concatenate([base,base+old,base+h])),e.gpu(np.tile(ph,(3,1))),m)
                r,u,v=clean.chunk(3)
                assert (v-r).mean(2).abs().max()<1e-10
                d=lambda x:((x.sqrt()-r.sqrt()).square().sum((1,2,3,4))*n/2).tolist()
                gen=torch.Generator(device='cuda').manual_seed(767010000+b*10000+c*1000+i)
                val=s.measure(torch.poisson(v*n,generator=gen)/n)
                for j,(a,f) in enumerate(zip(d(u),d(v))):
                    ref=org[c,i+j]
                    assert xy[j].tolist()==ref['xy']
                    rows.append([b,c,i+j,a,f,ref['xy'],ref['neg'],ref['pos'],val[j].tolist()])
        print(b,round(time.time()-t,2),flush=True)
    save(p/'scores.json',rows)
    for fam in [0,1,2,3]:
        rr=[r for r in rows if fam==3 or r[2]%3==fam]
        xy=np.array([x[5] for x in rr])
        print(fam,len(rr),np.median([x[3:5] for x in rr],0))
        for k in [6,7,8]:
            v=np.array([x[k] for x in rr])
            ok=v[:,:,0]>cuts
            if k>6:
                ok&=np.linalg.norm(v[:,:,1:]-xy[:,None],axis=2)<=10
            print(k,ok.sum(0))
if __name__=='__main__':
    main(sys.argv[1])
