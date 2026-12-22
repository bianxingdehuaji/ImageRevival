"""C15. Blind local reconstruction and phase controls. GT used for scoring only."""
from pathlib import Path
import sys, sqlite3, argparse
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
import numpy as np
import torch, tifffile
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from scipy.optimize import minimize
from Task4.PI_sLSSIM.audit_pair_detail import (ev, RUNS, tensor, angle, candidates,
    peak_indices, profiles, detect)


N=1004
def calibrate(pred,raw,side):
    # Exclude the target half plus a PSF guard strip.
    sl=slice(0,238) if side else slice(264,502)
    cut=lambda t:t[:,sl]
    yy,xx=np.mgrid[:N,:N]
    y,x=np.mgrid[:502,:502]*2+.5
    def blur(t,s):
        return ndi.gaussian_filter(t,s).reshape(502,2,502,2).mean((1,3))
    def hp(t):return t-ndi.gaussian_filter(t,6)
    dc=raw.mean(1)
    ac=(raw*np.exp(-2j*np.pi*np.arange(3)/3)[None,:,None,None]).mean(1)*2
    ref=cut(hp(dc.mean(0)))
    def score(s):
        z=cut(hp(blur(pred,s)))
        g=(z*ref).sum()/(z*z).sum()
        return np.mean((ref-g*z)**2)
    sigma=min(np.arange(1.5,5.1,.25),key=score)
    base=hp(blur(pred,sigma))
    fields=[]; params=[]
    for num,(d,a) in enumerate(zip(dc,ac)):
        gain=(cut(hp(d))*cut(base)).sum()/(cut(base)**2).sum()
        # Optimize sub-bin frequency on a disjoint region.
        z=cut(ndi.gaussian_filter(a,1)*hp(pred.reshape(502,2,502,2).mean((1,3))))
        spec=np.abs(np.fft.fft2(z,s=(502,502)))
        freq=np.fft.fftfreq(502)*502
        radius=np.hypot(freq[:,None],freq)
        spec[(radius<100)|(radius>235)]=0
        k=freq[np.array(np.unravel_index(spec.argmax(),spec.shape))]
        if pooled:
            # Modal frequency cluster from first blind pass, rounded to FFT bins.
            k=np.array([[176,16],[102,-145],[-75,-160]])[num]
        u=cut(y);v=cut(x)
        def power(q):
            return -abs(np.exp(-2j*np.pi*q[0]*u[:,0]/N)@z@np.exp(-2j*np.pi*q[1]*v[0]/N))
        q=minimize(power,k,method="Powell",bounds=list(zip(k-1.5,k+1.5)),tol=.001).x*2*np.pi/N
        wave=np.exp(1j*(q[0]*yy+q[1]*xx))
        p=blur(pred*wave,sigma)
        p=cut(p-p.mean()); r=cut(a)
        coef=(p.conj()*(r-r.mean())).sum()/(abs(p)**2).sum()
        corr=abs(coef)*np.std(p)/np.std(r)
        fields.append(np.stack([d/gain,a.real/gain/np.sqrt(2),a.imag/gain/np.sqrt(2)]))
        params.append((*q,coef/gain))
        print('cal',side,sigma,np.round(q*N/(2*np.pi),2),round(gain,1),round(abs(coef/gain),3),round(corr,3),flush=True)
    return np.array(fields),sigma,np.array(params)


from Task4.PI_sLSSIM.audit_raw_pairs import sites
from scipy.signal import peak_widths
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=PROJECT_ROOT/'output/Task4/PI_sLSSIM/audit_blind_pairs'
# Match C14 search grid.
single=[(m,0,w,0) for m in range(-2,3) for w in (1,1.5,2,2.5,3,4,5,6)]
double=[(m,g,w,r) for m in (-1,0,1) for g in range(5,11) for w in (1,1.5,2) for r in (.5,1,2)]
bank=np.array(single+double)
m,g,w,ratio=bank.T
unique,indices=np.unique(np.c_[np.r_[m-g/2,m+g/2],np.tile(w,2)],axis=0,return_inverse=True)
li,ri=indices.reshape(2,-1)
def propose(pred):
    t,c=tensor(ndi.gaussian_filter(pred,1))
    for axis,img in enumerate((pred,pred.T)):
        for y in range(40,len(img)-40,8):
            z=img[y-1:y+2].mean(0)
            p=find_peaks(ndi.gaussian_filter1d(z,1.6),prominence=.045,distance=6,width=4.5,wlen=25)
            for j,a,b in zip(p[0],p[1]['left_ips'],p[1]['right_ips']):
                center=int(round((a+b)/2))
                if not 40<center<N-40:continue
                r,s=(j,y) if axis else (y,j)
                if c[r,s]<.45 or angle(t[r,s],axis*np.pi/2)>25:continue
                yield np.array([y,center])[::1-2*axis],t[r,s],axis

def compare(center,phi,axis,cal):
    n=np.array([np.sin(phi),np.cos(phi)])
    if n[1-axis]<0:n=-n
    f,s,params=cal
    ij=np.mgrid[-4:5,-4:5].reshape(2,-1)+np.rint((center[:,None]-.5)/2).astype(int)
    pos=ij*2+.5
    x=n@(pos-center[:,None])
    q=params[:,:2].real
    k=q@n
    wave=params[:,2,None]*np.exp(1j*(q@pos))/np.sqrt(2)
    obs=f[:,:,ij[0],ij[1]]
    # Subtract a plane per direction/channel as background nuisance.
    design=np.c_[np.ones(x.size), (pos-center[:,None]).T]
    proj=np.linalg.pinv(design).T
    def resid(z):return z-(z@proj)@design.T
    obs=resid(obs)
    def ridge(m,w):
        var=w*w+s*s
        dx=x-m
        b=np.exp(-.5*dx**2/var)*w/np.sqrt(var)
        a=b[:,None,:]*wave*np.exp(-.5*s*s*((q*q).sum(1)-k*k*s*s/var)[:,:,None]-1j*k[:,None]*dx[:,None,:]*s*s/var[:,None,:])
        return np.stack([np.broadcast_to(b[:,None,:],a.shape),a.real,a.imag],2)

    u=ridge(unique[:,0,None],unique[:,1,None])
    b=resid(u[li]+ratio[:,None,None,None]*u[ri])
    yy=(obs*obs).sum(2)
    xy=np.einsum('mdcp,dcp->mdc',b,obs)
    xx=np.einsum('mdcp,mdcp->mdc',b,b)
    # Cyclically permute phases with fixed calibration. DC is unchanged.
    rot=np.exp(2j*np.pi/3*np.array([[1,-1,1],[-1,1,-1],[1,1,-1]]))
    cross=np.einsum('mdp,dp->md',b[:,:,1]-1j*b[:,:,2],obs[:,1]+1j*obs[:,2])
    def fit(xy,xx,yy):
        def train(a):return a.sum(1,keepdims=True)-a
        amp=np.maximum(0,train(xy))/np.maximum(train(xx),1e-10)
        score=amp*train(xy)
        loss=amp**2*xx-2*amp*xy+yy
        h=np.arange(3)
        i=score[:40].argmax(0);j=40+score[40:].argmax(0)
        one=loss[i,h];two=loss[j,h]
        best=40+np.argmax(np.maximum(xy[40:].sum(1),0)**2/np.maximum(xx[40:].sum(1),1e-10))
        return (1-two.sum()/max(one.sum(),1e-12),int((one>two).sum()),best)
    total=xx.sum(2),yy.sum(1)
    return n,[fit(xy.sum(2),*total),fit(xy[:,:,0],xx[:,:,0],yy[:,0])]+[fit(xy[:,:,0]+(cross*r).real,*total) for r in rot]

def restore(pred,raw):
    cal=[calibrate(pred,raw,i) for i in (0,1)]
    delta=np.zeros((6,N,N),np.float32)
    weights=np.zeros_like(delta)
    counts=np.zeros(6,int)
    coords=np.mgrid[-10:11,-10:11]
    coverage=np.zeros((2,N,N),bool)
    proposals=[]
    for num,(center,phi,axis) in enumerate(propose(pred),1):
        cy,cx=center[::1-2*axis]
        coverage[axis,cy,cx-2:cx+3]=True
        n,results=compare(center,phi,axis,cal[int(center[1]>=502)])
        proposals.append((center,n,results))
    budget=sum(score>=.02 and votes>=2 for _,_,results in proposals for score,votes,j in results[:1])
    chosen=[]
    for i in range(5):
        ranks=sorted(range(len(proposals)),key=lambda z:proposals[z][2][i][0],reverse=True)
        chosen.append(set([z for z in ranks if proposals[z][2][i][1]>=2][:budget]))
    for zidx,(center,n,results) in enumerate(proposals):
        x=n@coords.reshape(2,-1)
        along=n[::-1]@(coords*np.array([[[-1]],[[1]]])).reshape(2,-1)
        taper=np.clip((9-np.abs(x))/3,0,1)*np.exp(-.5*(along/3.3)**2)
        sl=tuple(slice(i-10,i+11) for i in center)
        patch=pred[sl].ravel()
        for i,(score,votes,j) in enumerate(results+[results[0]]):
            if matched and i<5:
                if zidx not in chosen[i]:continue
            elif score<.02 or votes<(3 if i==5 else 2):continue
            counts[i]+=1
            off,gap,width,r=bank[j]
            z=x-off
            shape=np.exp(-.5*((z+gap/2)/width)**2)+r*np.exp(-.5*((z-gap/2)/width)**2)
            bg=np.percentile(patch,10)
            amp=max(0,np.dot(taper*shape,patch-bg)/np.dot(taper,shape**2))
            ix=(i,)+sl
            delta[ix]+=(taper*(bg+amp*shape-patch)).reshape(21,21)
            weights[ix]+=taper.reshape(21,21)
    print("sites",num,*counts,flush=True)
    return np.clip(pred+.85*delta/np.maximum(1,weights),0,1),coverage

def evaluate(gt,pred,out,weights,cell):
    a,b,_=sites(gt)
    allneg=b
    b=b[:,np.random.default_rng(14).choice(b.shape[1],150,replace=False)]
    d=a[3]-a[2]
    def hits(im):return detect(profiles(im,a),d)['hit']
    def split(im,b=b):
        vals=profiles(im,b)[:,:17]
        ans=[]
        for z in vals:
            p=find_peaks(z,prominence=.035,distance=4)[0]
            ans.append(any(i<=8<=j and 5<=j-i<=10 and z[i:j+1].min()<=.8*min(z[i],z[j]) for i,j in zip(p,p[1:])))
        return np.array(ans)
    base=hits(pred);neg=split(pred)
    nearby=weights[a[0],a[1],(a[2]+a[3])//2]
    print('coverage',cell,nearby.sum(),(nearby&~base).sum(),flush=True)
    print('base',cell,len(d),base.sum(),neg.sum(),flush=True)
    for name,im in zip(['full','dc','shuffle1','shuffle2','shuffle3','strict'],out):
        h=hits(im);s=split(im)
        gain=h&~base
        if name=='full':
            print('allneg',cell,allneg.shape[1],split(pred,allneg).sum(),(split(im,allneg)&~split(pred,allneg)).sum(),flush=True)
        mse=np.mean((im-gt)**2)
        print('result',cell,name,h.sum(),gain.sum(),(base&~h).sum(),s.sum(),(s&~neg).sum(),(gain&(d<=6)).sum(),(gain&(d<=6)).sum()-(base&~h&(d<=6)).sum(),round(10*np.log10(np.mean((pred-gt)**2)/mse),6),flush=True)
        if name=='full':
            gallery(cell,a,gt,pred,im,gain,base&~h,b,s&~neg)

def gallery(cell,a,gt,pred,im,gain,loss,b,false):
    fig,axes=plt.subplots(3,4,figsize=(10,7))
    for row,(label,cand,mask) in enumerate([('Recovered',a,gain),('Lost',a,loss),('False split',b,false)]):
        ax=axes[row]
        if not mask.any():
            for p in ax:p.axis('off')
            ax[0].text(.1,.5,label+' - none')
            continue
        site=cand[:,mask][:,0]
        axis,y,l,r=site
        j=(l+r)//2
        for p,img,title in zip(ax,[gt,pred,im],['Reference','L1','Repaired']):
            z=(img.T if axis else img)[y-16:y+17,j-16:j+17]
            p.imshow(z,cmap='gray',vmin=0,vmax=.75)
            p.axhline(16,color='orange',lw=.6)
            p.set_title(title)
            p.axis('off')
            ax[3].plot(range(-12,13),z[15:18,4:29].mean(0),label=title)
        ax[3].set_title(label)
        ax[3].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT/f'cell_{cell}_comparison.png',dpi=125)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ckpt',type=Path)
    global pooled,OUT,matched
    parser.add_argument('--matched',action='store_true')
    parser.add_argument('--pooled',action='store_true')
    args=parser.parse_args()
    pooled=args.pooled
    matched=args.matched
    if matched: OUT=OUT/'matched'
    if pooled: OUT=OUT/'pooled'
    OUT.mkdir(exist_ok=True,parents=True)
    torch.backends.cudnn.benchmark=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db=sqlite3.connect((PROJECT_ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    path=PROJECT_ROOT/db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=17").fetchone()[0]
    model,cfg=ev.load_entry_model(args.ckpt or path,device)
    for raw_path,gt_path in ev.discover_task4_samples(ev.resolve_task4_split_dir(PROJECT_ROOT,"val")):
        if not raw_path.name.startswith('Microtubules'):continue
        raw=ev.align_raw_stack_to_size(ev.load_raw_sim_stack(raw_path,expected_frames=9),N,N)
        pred=ev.infer_tiled_raised_cosine(model,raw,device=device,psf_sigma_px=cfg["psf_sigma"],
                      input_mode=cfg["input_mode"],frame_equalize=cfg["frame_equalize"])
        out,weights=restore(pred,tifffile.imread(raw_path).astype(float).reshape(3,3,502,502))
        evaluate(ev.load_grayscale_2d(gt_path),pred,out,weights,raw_path.stem.split('_')[2])

if __name__=='__main__':
    main()

