"""Reference energy and carrier orientation QC. No scoring of reconstructions."""
from bsim_c53_data import D,ZIP,zipfile,array,series,np
from report_c54_response import store
from scipy import fft

def main():
    freq=fft.fftfreq(512)
    rad=np.hypot(freq[:,None],freq)
    win=np.outer(np.hanning(512),np.hanning(512))
    res={}
    peaks={}
    with zipfile.ZipFile(ZIP) as z:
        for name,p,attrs,raw in series(z):
            res[name]={}
            peaks[name]=[]
            for stack in raw:
                v=[]
                for row in stack.reshape(3,3,256,256):
                    u=(row*np.exp(-2j*np.pi*np.arange(3)/3)[:,None,None]).mean(0)
                    idx=np.unravel_index(np.argmax(abs(np.fft.fft2(u-u.mean()))),u.shape)
                    v.append((np.fft.fftfreq(256)[list(idx)]/.065).tolist())
                peaks[name].append(v)
            for label in ['sim_sr','sim_sr_fista']:
                frames=array(z,p+'/'+label).reshape(2,512,512)
                zz=abs(fft.fft2((frames-frames.mean((1,2),keepdims=True))*win))**2
                powers=np.array([zz[:,(rad>=u)&(rad<=v)].sum(1)/zz.sum((1,2)) for u,v in [(.15,.30),(.22,.34)]])
                res[name][label]=powers.tolist()
    store(D/'reference_power.json',res)
    store(D/'camera_peaks.json',peaks)

if __name__=="__main__":
    main()
