"""Post hoc scoring only. Compare raw complex AC with true perturbation in a 7x7 ROI."""
from ie_bg_transfer import e,scene,detector,sys,time,torch,Path,save,root,digest,PROJECT_ROOT,np
import json
from scipy.ndimage import uniform_filter
def cpu(z):
    f=np.fft.fftfreq(128)/2
    r=np.hypot(f[:,None],f)
    t=np.arange(3)*2*np.pi/3
    a=[]
    for y,(ky,kx) in zip(z,e.K):
        d=np.hypot(f[:,None]-ky,f-kx)
        ft=np.fft.fft2(np.einsum('phw,p->hw',y,np.cos(t)-1j*np.sin(t))/3)
        valid=(r<=.21)&(d>=.211)&(d<=.321)
        box=lambda x:uniform_filter(x,5,mode='wrap')
        spec=box(np.abs(ft*valid)**2)/np.maximum(.04,box(valid.astype(float)))
        a.append(np.fft.ifft2(ft*valid/np.sqrt(np.maximum(spec,1e-16))))
    avg=lambda x:uniform_filter(x,7,mode='wrap')
    dc=avg(z.mean((0,1)))
    v=avg((np.abs(a)**2).sum(0)/np.maximum(.01,dc))[16:112,16:112]
    y,x=np.unravel_index(v.argmax(),v.shape)
    return [v.max()/v.mean(),2*y-95.5,2*x-95.5]
@torch.inference_mode()
def main():
    e.prepare()
    p=root/'contextbg03'
    read=lambda f:json.loads((p/f).read_text())
    cut=json.loads((root/'contextbg02/lock.json').read_text())['cuts'][3]
    result=[]
    n=16
    for b in range(4):
        stream=76402+b
        archive={(r['i'],r['m'],r['p']):r for r in read(f'test{b}.json')}
        for i in range(0,256,n):
            base,h,ph,xy=map(np.array,zip(*(scene(stream,b,j) for j in range(i,i+n))))
            obj=e.gpu(np.concatenate([base,base+h]))
            phase=e.gpu(np.tile(ph,(2,1)))
            rng=torch.Generator(device='cuda').manual_seed(stream*100000+b*1000+i)
            for m in [0.,.4,.8]:
                clean=e.forward(obj,phase,m)
                target=e.ac(clean[n:]-clean[:n]).cpu().numpy()
                for light in [450,900]:
                    z=torch.poisson(clean*light,generator=rng)/light
                    if not m:
                        continue
                    a,peaks=detector(z)
                    a=a.cpu().numpy()
                    peaks=peaks[:,3].cpu().numpy()
                    if i==0:
                        assert np.allclose(cpu(z[n].cpu().numpy()),peaks[n],rtol=1e-8)
                    for j in range(n):
                        r=archive[i+j,m,light]
                        assert np.allclose(peaks[[j,n+j]],[r['neg'][3],r['pos'][3]],rtol=1e-8)
                        y,x=np.rint((xy[j]-.5)/2+64).astype(int)
                        s=np.s_[:,y-3:y+4,x-3:x+4]
                        u=target[j][s]
                        def cos(v):
                            return float(np.vdot(u,v).real/(np.linalg.norm(u)*np.linalg.norm(v)))
                        hit=peaks[n+j,0]>cut and np.linalg.norm(peaks[n+j,1:]-xy[j])<=10
                        result.append([b,i+j,m,light,bool(hit),cos(a[j][s]),cos(a[n+j][s])])
    v=np.array(result)
    for mask in [v[:,4]==1,v[:,4]==0,v[:,2]==.4,v[:,2]==.8]:
        x=v[mask,5:]
        print(len(x),np.median(x,0),np.sum(x[:,1]>0),np.sum(x[:,1]>x[:,0]))
    f=p/'alignment.json'
    if f.exists():
        assert read(f.name)==result
    elif '--archive' in sys.argv:
        save(f,result)
if __name__=='__main__':
    main()
