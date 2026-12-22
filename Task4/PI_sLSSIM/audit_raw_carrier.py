"""Cross-direction raw-only check. No network, reference image or target AC in predictor."""
from pathlib import Path
import sys,json
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
from Task4.PI_sLSSIM.audit_carrier import Q,HOLDOUT,ROOT,hp
from scipy.optimize import minimize
from scipy import ndimage as ndi
import numpy as np
import tifffile

def score(stack):
    dc=stack.mean(1)
    ac=(stack*np.exp(-2j*np.pi*np.arange(3)/3)[None,:,None,None]).mean(1)*2
    y,x=np.ogrid[:502,:502]
    freq=np.fft.fftfreq(502)*502
    radius=np.hypot(freq[:,None],freq)
    def carrier(q):
        return np.exp(2j*np.pi*(q[0]*y+q[1]*x)/502)
    rows=[]
    for j in range(3):
        # Approximate sample intensity from DC in the two OTHER orientations.
        obj=np.delete(dc,j,axis=0).mean(0)
        obj=np.maximum(obj-np.percentile(obj,5),0)
        signal=hp(ac[j])
        proxy=ndi.gaussian_filter(ac[j],1)*hp(obj)
        for fit,test in [(slice(12,238),slice(264,490)),(slice(264,490),slice(12,238))]:
            z=proxy[12:-12,fit]
            spec=abs(np.fft.fft2(z,s=(502,502)))
            spec[(radius<100)|(radius>235)]=0
            k=freq[np.array(np.unravel_index(spec.argmax(),spec.shape))]
            def loss(q):
                return -abs(np.exp(-2j*np.pi*q[0]*np.arange(len(z))/502)@z@
                            np.exp(-2j*np.pi*q[1]*np.arange(z.shape[1])/502))
            blind=minimize(loss,k,method='Powell',bounds=list(zip(k-1.5,k+1.5)),tol=.001).x
            row=[]
            for q in (blind,Q[j],Q[j]+[0,1],-Q[j]):
                v=hp(ndi.gaussian_filter(obj*carrier(q),1.25))
                a=v[12:-12,fit]
                r=signal[12:-12,fit]
                g=np.vdot(a,r)/np.vdot(a,a).real
                corr=abs(np.vdot(a,r))/(np.linalg.norm(a)*np.linalg.norm(r))
                target=signal[12:-12,test]
                val=1-np.mean(abs(target-g*v[12:-12,test])**2)/np.mean(abs(target)**2)
                row.append([float(corr),float(val)])
            rows.append(row)
    return rows

if __name__=='__main__':
    out=[]
    for c in HOLDOUT:
        r=score(tifffile.imread(ROOT/'raw'/f'Microtubules_Cell_{c:03d}_level_02.tif').astype(float).reshape(3,3,502,502))
        print('RAW',c,json.dumps(r),flush=True)
        out.append(r)
    a=np.array(out)
    draws=np.random.default_rng(21).integers(len(out),size=(10000,len(out)))
    v=a[:,:,:,1].mean(1)
    for name,d in zip(['blind','locked','offset1','sign','locked-blind'],[*v.T,v[:,1]-v[:,0]]):
        print(name,d.mean(),np.quantile(d[draws].mean(1),[.025,.975]),sum(d>0))
