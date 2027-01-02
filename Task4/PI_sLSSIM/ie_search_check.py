"""Independent CPU implementation of corrected physical scores. CUDA replays shot draws only."""
import ie_search as s
from ie_search import np,torch,sys,root,json,hashlib,save
from scipy.ndimage import uniform_filter,zoom
from scipy.fft import fft2,ifft2
def avg(v,n):
    return uniform_filter(v,n,mode='wrap')
def cpu(z):
    y,x=np.indices((256,256))
    fy,fx=np.meshgrid(np.fft.fftfreq(256),np.fft.fftfreq(256),indexing='ij')
    r=np.hypot(fy,fx)
    band=(r>=.211)&(r<=.321)
    out=np.zeros((256,256))
    for (ky,kx),w in zip(s.e.K,z):
        a=np.fft.fft(w,axis=0)[1]/3
        phase=2*np.pi*(ky*y+kx*x)
        ph=np.angle((a*np.exp(-1j*(phase[::2,::2]+np.pi*(ky+kx)))).mean())
        v=np.tile(fft2(a),(2,2))
        u=np.hypot(fy-ky,fx-kx)
        # adjoint of two-pixel box integration in each dimension
        kernel=(1+np.exp(-2j*np.pi*fy))*(1+np.exp(-2j*np.pi*fx))/4
        vv=np.where((r<=.21)&(u>=.211)&(u<=.321),v*kernel*s.e.OTF,0)
        out+=(ifft2(vv)*np.exp(-1j*(phase+ph))).real
    spec=fft2(out)*band
    power=avg(abs(spec)**2,11)/np.maximum(avg(band.astype(float),11),.001)
    h=ifft2(spec/np.sqrt(np.maximum(power,1e-5*power.mean()))).real
    h/=np.sqrt(zoom(avg(z.mean((0,1)),7),2,order=1,mode='nearest',grid_mode=True))
    cut=np.s_[32:-32,32:-32]
    def score(img):
        t=img[cut]
        i,j=np.unravel_index(t.argmax(),t.shape)
        return [float(t.max()/t.mean()),int(i-96),int(j-96)]
    energy=score(avg(h*h,13))
    x,y=x-128,y-128
    def proj(a):
        return x*np.cos(a)+y*np.sin(a)
    hf=fft2(h)*band
    scores=[]
    for i in range(28):
        if i<16:
            v=proj(i*np.pi/16)
            w=np.exp(-(x*x+y*y)/128+2j*np.pi*(.26*v+.002*v*v))
        else:
            w=sum(np.exp(-proj(a)**2/1.45-(proj(a+np.pi/2)-6)**2/56)
                  for a in (np.arange(3)*2*np.pi/3+(i-16)*np.pi/18))
        t=score(abs(np.fft.fftshift(ifft2(hf*np.conj(fft2(w)))))**2)
        t[0]*=2 if i<16 else 1
        scores.append(t)
    return np.array([energy,max(scores)])
@torch.inference_mode()
def main(tag):
    s.e.prepare()
    p=root/tag
    read=lambda f:json.loads((p/f).read_text())
    stream=read('protocol.json')['stream']
    small=stream==76501
    n=6 if small else (16 if stream==76801 else 8)
    result=[]
    for b in range(4):
        rows=read(f'test{b}.json')
        for c in range(4):
            z,gt,ph,xy=s.batch(stream+b+1,b,c,0,n,False)
            j=(b+c)%6
            row=next(r for r in rows if r['i']==j and r['c']==c)
            assert row['xy']==xy[j].tolist()
            for a,key in enumerate(['neg','pos']):
                v=z[j+a*n].cpu().numpy()
                assert hashlib.sha256(v.tobytes()).hexdigest()==row['sha'][a]
                calc=cpu(v)
                val=np.array(row[key][1:])
                diff=abs(calc-val)
                result.append([b,c,j,a,float(diff[:,0].max()),int(diff[:,1:].max())])
    print(tag,np.max(result,axis=0))
    assert np.max(result,axis=0)[-1]==0 and np.max(result,axis=0)[-2]<.002
    if (p/'cpu.json').exists():
        assert read('cpu.json')==result
    elif '--archive' in sys.argv:
        save(p/'cpu.json',result)
if __name__=='__main__':
    main(sys.argv[1])
