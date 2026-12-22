"""C14: spatially cross-calibrated local SIM template comparison. No training."""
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
# Signed carrier convention for sum(raw_j exp(-2 pi i j/3)).
K=np.array([[176,16],[102,-144],[-75,-160]])
def calibrate(gt,raw,side):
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
        z=cut(hp(blur(gt,s)))
        g=(z*ref).sum()/(z*z).sum()
        return np.mean((ref-g*z)**2)
    sigma=min(np.arange(1.5,5.1,.25),key=score)
    base=hp(blur(gt,sigma))
    fields=[]; params=[]
    for k,d,a in zip(K,dc,ac):
        gain=(cut(hp(d))*cut(base)).sum()/(cut(base)**2).sum()
        # Optimize sub-bin frequency on a disjoint region.
        z=cut(ndi.gaussian_filter(a,1)*hp(gt.reshape(502,2,502,2).mean((1,3))))
        u=cut(y);v=cut(x)
        def power(q):
            return -abs(np.exp(-2j*np.pi*q[0]*u[:,0]/N)@z@np.exp(-2j*np.pi*q[1]*v[0]/N))
        q=minimize(power,k,method="Powell",bounds=list(zip(k-1,k+1)),tol=.001).x*2*np.pi/N
        wave=np.exp(1j*(q[0]*yy+q[1]*xx))
        p=blur(gt*wave,sigma)
        p=cut(p-p.mean()); r=cut(a)
        coef=(p.conj()*(r-r.mean())).sum()/(abs(p)**2).sum()
        corr=abs(coef)*np.std(p)/np.std(r)
        fields.append(np.stack([d/gain,a.real/gain/np.sqrt(2),a.imag/gain/np.sqrt(2)]))
        params.append((*q,coef/gain))
        print('cal',side,sigma,np.round(q*N/(2*np.pi),2),round(gain,1),round(abs(coef/gain),3),round(corr,3),flush=True)
    return np.array(fields),sigma,np.array(params)

def sites(gt):
    t,c=tensor(gt)
    a=candidates(gt); loc=peak_indices(a)
    ok=((a[3]-a[2]<=10)&(c[loc].min(0)>=.5)&(angle(t[loc],a[0]*np.pi/2).max(0)<=25)&(angle(*t[loc])<=20))
    pairs=a[:,ok]
    neg=[]
    for axis,img in enumerate((gt,gt.T)):
        for y in range(40,len(img)-40,8):
            z=img[y-1:y+2].mean(0)
            p=find_peaks(z,prominence=.07,distance=4)[0]
            for j in p:
                r,s=(j,y) if axis else (y,j)
                if 40<j<N-40 and (abs(p-j)<=10).sum()==1 and c[r,s]>=.5 and angle(t[r,s],axis*np.pi/2)<=25:
                    neg.append((axis,y,j,j))
    return pairs,np.array(neg).T,t

# Infinite straight Gaussian ridges under sinusoidal illumination convolved
# analytically with an isotropic Gaussian. Pixel integration absorbed into sigma.
def compare(site,t,cal):
    axis,y,l,r=site
    center=np.array([y,(l+r)/2])[::1-2*axis]
    u,v=peak_indices(site[:,None])
    phi=np.angle(np.exp(2j*t[u,v]).mean())/2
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
        a=b*wave*np.exp(-.5*s*s*((q*q).sum(1)-k*k*s*s/var)[:,None]-1j*k[:,None]*dx*s*s/var)
        return np.stack([np.broadcast_to(b,a.shape),a.real,a.imag],1)
    bank=[]; gaps=[]
    for m in (-2,-1,0,1,2):
        for w in (1,1.5,2,2.5,3,4,5,6):
            bank.append(ridge(m,w));gaps.append(0)
    for m in (-1,0,1):
        for gap in (5,6,7,8,9,10):
            for w in (1,1.5,2):
                left,right=ridge(m-gap/2,w),ridge(m+gap/2,w)
                for ratio in (.5,1,2):
                    bank.append(left+ratio*right);gaps.append(gap)
    b=resid(np.array(bank))
    yy=(obs*obs).sum(2)
    xy=(b*obs).sum(3)
    xx=(b*b).sum(3)
    def fit(ch):
        cross=xy[:,:,ch].sum(2)
        norm=xx[:,:,ch].sum(2)
        def train(a):return a.sum(1,keepdims=True)-a
        amp=np.maximum(0,train(cross))/np.maximum(train(norm),1e-10)
        score=amp*train(cross)
        loss=amp[:,:,None]**2*xx-2*amp[:,:,None]*xy+yy
        h=np.arange(3)
        i=score[:40].argmax(0);j=40+score[40:].argmax(0)
        one=loss[i,h];two=loss[j,h]
        return (one[:,ch].sum()-two[:,ch].sum())/max(one[:,ch].sum(),1e-12), (one.sum(1)>two.sum(1)).sum(), np.median(np.array(gaps)[j]),(one[:,1:]-two[:,1:]).sum()/yy[:,1:].sum()
    return (*fit(slice(None)),fit(slice(1,None))[0],fit(slice(0,1))[0])
def summarize(path):
    from scipy.stats import mannwhitneyu
    rows=[line.split()[1:] for line in path.read_text(encoding="utf-8-sig").splitlines() if line.startswith("row ")]
    data=np.array(rows,float)
    assert np.isfinite(data).all()
    cell,axis,y,l,r=data[:,:5].T
    hits=data[:,5:11]
    full,votes,gap,ac_delta,ac,dc=data[:,11:].T
    pos=r>l
    neg=~pos
    missed=pos&(hits.sum(1)==0)
    assert len(data)==1738 and pos.sum()==538
    # Hard negatives: broadest quarter of isolated GT peaks per field.
    from scipy.signal import peak_widths
    hard=np.zeros(len(pos),bool)
    for raw_path,gt_path in ev.discover_task4_samples(ev.resolve_task4_split_dir(PROJECT_ROOT,"val")):
        if not gt_path.name.startswith("Microtubules"):
            continue
        gt=ev.load_grayscale_2d(gt_path)
        indices=np.flatnonzero(neg&(cell==int(gt_path.stem.split('_')[2])))
        widths=[]
        for i in indices:
            img=gt.T if axis[i] else gt
            j=int(y[i])
            widths.append(peak_widths(img[j-1:j+2].mean(0),[int(l[i])],wlen=21)[0][0])
        hard[indices[np.argsort(widths)[-38:]]]=True
    groups=[neg,pos,missed,pos&(hits[:,::2].sum(1)==0),pos&(hits[:,1::2].sum(1)==0),pos&(hits.sum(1)==6)]
    print("columns: single, pair, all miss, L1 miss, P7 miss, all hit")
    for flag in [np.ones(len(pos),bool),full>0,(full>0)&(votes==3)]:
        print([int(flag[m].sum()) for m in groups])
    flags=[]
    stats=[]
    for name,score in [('full',full),('AC',ac),('DC',dc)]:
        flag=np.zeros(len(pos),bool)
        for c in np.unique(cell):
            flag[cell==c]=score[cell==c]>np.quantile(score[neg&(cell!=c)],.95)
        print(name,'LOCO 95%', [int(flag[m].sum()) for m in groups])
        stats.append([])
        flags.append(flag)
        strong=flag&(votes==3)
        print('broad false',int((hard&flag).sum()),int(hard.sum()))
        if name=='full':
            print('strict',int((strong&neg).sum()),int((strong&missed).sum()),int((strong&missed&(abs(gap-(r-l))<=1)).sum()))
        print('by spacing',[(i,int((missed&(r-l==i)).sum()),int((flag&missed&(r-l==i)).sum())) for i in range(5,11)])
        for m in groups[1:]:
            auc=[]
            for c in np.unique(cell):
                p=score[m&(cell==c)]
                n=score[neg&(cell==c)]
                if p.size:
                    auc.append(mannwhitneyu(p,n).statistic/(p.size*n.size))
            stats[-1].append(auc)
            print(round(np.mean(auc),4),np.round(auc,3))
        if name=='full':
            match=abs(gap-(r-l))<=1
            print("gap within 1",[int((flag&match&m).sum()) for m in groups])
            print("misses per field",[(int(c),int((missed&(cell==c)).sum()),int((missed&flag&(cell==c)).sum())) for c in np.unique(cell)])
            print('strict examples',data[strong&missed&match][:2].round(3))

    for mask in [missed,missed&(r-l<=6),neg]:
        print('both,full only,DC only',[(mask&m).sum() for m in (flags[0]&flags[2],flags[0]&~flags[2],~flags[0]&flags[2])])
        print('net by field',[int((mask&flags[0]&(cell==i)).sum()-(mask&flags[2]&(cell==i)).sum()) for i in np.unique(cell)])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=PROJECT_ROOT/'output/Task4/PI_sLSSIM/audit_raw_pairs'
    dest.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(10,4),sharey=True)
    for ax,j,label in zip(axes,[0,1,4],['All pairs','Missed by all six','Detected by all six']):
        vals=np.array([s[j] for s in stats])
        for v in vals.T:
            ax.plot(range(3),v,'o-',color='#8aa3bc',alpha=.55,lw=1,ms=4)
        ax.plot(range(3),vals.mean(1),'o-',color='#a33817',lw=2.5)
        ax.axhline(.5,color='gray',ls='--')
        ax.set_xticks(range(3),['Full','AC only','DC only'])
        ax.set_title(label)
        ax.set_ylim(0,1.03)
    axes[0].set_ylabel('AUC vs isolated peaks')
    fig.suptitle('C14   |   Held-out orientation scores by field (red = mean)')
    fig.tight_layout()
    fig.savefig(dest/'auc_comparison.png',dpi=155)
    plt.close(fig)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ckpt',nargs=6,type=Path)
    parser.add_argument('--limit',type=int,default=8)
    parser.add_argument('--summary',type=Path)
    args=parser.parse_args()
    if args.summary:
        return summarize(args.summary)
    torch.backends.cudnn.benchmark=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db=sqlite3.connect((PROJECT_ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    models=[]
    for ids in RUNS.values():
        for rid in (ids[0],ids[-1]):
            path=PROJECT_ROOT/db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?",(rid,)).fetchone()[0]
            models.append(ev.load_entry_model(args.ckpt[len(models)] if args.ckpt else path,device))
    samples=ev.discover_task4_samples(ev.resolve_task4_split_dir(PROJECT_ROOT,"val"))
    for raw_path,gt_path in [p for p in samples if p[1].name.startswith("Microtubules")][:args.limit]:
        gt=ev.load_grayscale_2d(gt_path)
        a,b,t=sites(gt)
        b=b[:,np.random.default_rng(14).choice(b.shape[1],min(150,b.shape[1]),replace=False)]
        print(gt_path.name,a.shape,b.shape,flush=True)
        raw=ev.align_raw_stack_to_size(ev.load_raw_sim_stack(raw_path,expected_frames=9),*gt.shape)
        hits=[]
        for m,cfg in models:
            pred=ev.infer_tiled_raised_cosine(m,raw,device=device,psf_sigma_px=cfg["psf_sigma"],
                      input_mode=cfg["input_mode"],frame_equalize=cfg["frame_equalize"])
            hits.append(detect(profiles(pred,a),a[3]-a[2])["hit"])
        raw=tifffile.imread(raw_path).astype(float).reshape(3,3,502,502)
        cal=[calibrate(gt,raw,i) for i in (0,1)]
        for i,site in enumerate(np.c_[a,b].T):
            axis,y,l,r=site
            side=int((y if axis else (l+r)/2)>=502)
            res=compare(site,t,cal[side])
            print('row',gt_path.stem.split('_')[2],*site,*([int(h[i]) for h in hits] if i<a.shape[1] else [-1]*6),*res,flush=True)

if __name__=="__main__":
    main()

