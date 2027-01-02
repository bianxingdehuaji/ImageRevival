"""Transfer locked thresholds to independent scenes. No calibration calls."""
from ie_bg_whiten import e,detector,sys,time,torch,Path,save,root,digest,PROJECT_ROOT,np
from ie_free import fft2,ifft2,Xf,Yf,gaussian_filter
import json
original=e.scene
def scene(stream,b,i):
    base,h,phase,xy=original(stream,2+b%2,i)
    if b>=2:
        g=np.random.default_rng([stream,i,997])
        z=g.normal(size=base.shape)
        if b==2:
            t=g.uniform(0,np.pi)
            u=Xf*np.cos(t)+Yf*np.sin(t)
            v=Yf*np.cos(t)-Xf*np.sin(t)
            a=ifft2(fft2(z)*np.exp(-2*np.pi**2*((.85*u)**2+(4*v)**2))).real
            a=np.tanh(a/a.std())
        else:
            field=gaussian_filter(z,8,mode='wrap')
            dots=(g.random(z.shape)<.024)*(field>field.std())
            a=gaussian_filter(dots.astype(float),1.1,mode='wrap')
            a-=a.mean()
        base=.5+.29*a/abs(a).max()
    return base,h,phase,xy
@torch.inference_mode()
def main(tag):
    assert tag.isalnum() and tag.startswith('context')
    t=time.time()
    parent=root/'contextbg02'
    pr=json.loads((parent/'protocol.json').read_text())
    assert pr['physics']==digest(Path(e.__file__)) and pr['code']==digest(Path(__file__).with_name('ie_bg_whiten.py'))
    lock=digest(parent/'lock.json')
    assert lock==json.loads((parent/'complete.json').read_text())['lock']
    e.prepare()
    e.scene=scene
    e.detector=detector
    p=root/tag
    p.mkdir(exist_ok=False)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),parent=digest(parent/'protocol.json'),
        plan=digest(PROJECT_ROOT/'report/2026-12-31_IE_bg_transfer.md'),names=pr['names'],stream=76402,lock=lock))
    for b in range(4):
        assert digest(parent/'lock.json')==lock
        rows=[r for i in range(0,256,16) for r in e.block(76402+b,b,i,16,False)]
        assert len(rows)==1536
        save(p/f'test{b}.json',rows)
        print(b,time.time()-t,flush=True)
    save(p/'complete.json',dict(seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),lock=lock,
         files=[digest(p/f'test{b}.json') for b in range(4)]))
if __name__=='__main__':
    main(sys.argv[1])
