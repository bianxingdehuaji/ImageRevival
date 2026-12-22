"""C21 exploratory three-region validation of raw AC prediction, no DPR or GT."""
from pathlib import Path
import sys,json
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
from Task4.PI_sLSSIM.audit_carrier import Q,HOLDOUT,ROOT,hp
from scipy import ndimage as ndi
import numpy as np
import tifffile

def scores(stack):
    dc=stack.mean(1)
    ac=(stack*np.exp(-2j*np.pi*np.arange(3)/3)[None,:,None,None]).mean(1)*2
    y,x=np.ogrid[:502,:502]
    slices=[slice(14,150),slice(183,319),slice(352,488)]
    out=[]
    for j,q in enumerate(Q):
        obj=np.delete(dc,j,axis=0).mean(0)
        obj=np.maximum(obj-np.percentile(obj,5),0)
        target=hp(ac[j])
        for dy,dx in [(0,0),(0,.5),(0,1),(.5,0),(1,0)]:
            wave=np.exp(2j*np.pi*((q[0]+dy)*y+(q[1]+dx)*x)/502)
            model=hp(ndi.gaussian_filter(obj*wave,1.25))
            per=[]
            for axis in [0,1]:
                u,v=(model,target) if axis==0 else (model.T,target.T)
                def metrics(idx,g):
                    r=v[14:-14,slices[idx]]
                    a=u[14:-14,slices[idx]]
                    return float(1-np.mean(abs(r-g*a)**2)/np.mean(abs(r)**2))
                for i in (0,2):
                    r=v[14:-14,slices[i]]
                    a=u[14:-14,slices[i]]
                    g=np.vdot(a,r)/np.vdot(a,a).real
                    corr=abs(np.vdot(a,r))/(np.linalg.norm(a)*np.linalg.norm(r))
                    per.append([float(corr),metrics(1,g),metrics(2-i,g)])
            out.append(per)
    return out

def summarize(data):
    a=np.array(data).reshape(len(data),3,5,4,3)
    draws=np.random.default_rng(21).integers(len(data),size=(10000,len(data)))
    for name,x in [('locked',a[:,:,0]),('mixed',a),('offset-half',a[:,:,[1,3]]),('offset-one',a[:,:,[2,4]])]:
        x=x.reshape(len(data),-1,3)
        # Select half within each field, same coverage across predictors.
        def pick(idx):
            indices=np.argsort(x[:,:,idx],axis=1)[:,x.shape[1]//2:]
            return np.take_along_axis(x[:,:,2],indices,axis=1)
        corr,valid=pick(0),pick(1)
        d=valid.mean(1)-corr.mean(1)
        baseline=x[:,:,2]
        harm=(valid<0).mean(1)-(baseline<0).mean(1)
        print(name,'all harm',np.mean(baseline<0),'harm difference vs random CI',
              np.quantile(harm[draws].mean(1),[.025,.975]),'valid CI',
              np.quantile(valid.mean(1)[draws].mean(1),[.025,.975]))
        print(name,'all/corr/valid',x[:,:,2].mean(),corr.mean(),valid.mean(),
              'harm',np.mean(corr<0),np.mean(valid<0),'diffCI',np.quantile(d[draws].mean(1),[.025,.975]))

if __name__=='__main__':
    data=[]
    for c in HOLDOUT:
        result=scores(tifffile.imread(ROOT/'raw'/f'Microtubules_Cell_{c:03d}_level_02.tif').astype(float).reshape(3,3,502,502))
        print('TRI',c,json.dumps(result),flush=True)
        data.append(result)
    summarize(data)
