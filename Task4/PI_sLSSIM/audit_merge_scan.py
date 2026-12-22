"""C16. Fixed-budget blind proposals and field-held-out error control."""
from pathlib import Path
import sys,sqlite3,argparse,json
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
import torch,tifffile
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks,peak_widths
from Task4.PI_sLSSIM import audit_blind_pairs as prev
from Task4.PI_sLSSIM.audit_blind_pairs import (ev,N,tensor,angle,profiles,detect,
    propose,compare,calibrate,sites,bank)
prev.pooled=False
OUT=PROJECT_ROOT/'output/Task4/PI_sLSSIM/audit_merge_scan'

def features(pred,paired=False):
    # Scan both axes. Compare shoulders to outer background and midpoint.
    for axis,img in enumerate((pred,pred.T)):
        t,c=tensor(ndi.gaussian_filter(img,1))
        z=ndi.uniform_filter1d(img,3,axis=0)[40:-40:8]
        z=ndi.gaussian_filter1d(z,.8,axis=1)
        sample=lambda a,k: np.roll(a,-k,axis=1)
        flank=lambda sign:np.maximum.reduce([sample(z,k*sign) for k in (2,3,4,5)])
        low=np.minimum(flank(1),flank(-1))
        edge=np.maximum(np.minimum(sample(z,8),sample(z,9)),np.minimum(sample(z,-8),sample(z,-9)))
        contrast=np.maximum(low-edge,0)
        width=contrast/(np.maximum(z-edge,0)+.05)
        valley=(low-z)/(low+.04)
        curvature=(sample(z,2)+sample(z,-2)-2*z)/(low+.04)
        shoulder=np.minimum(sample(z,3),sample(z,-3))-z
        # Average axial orientations on either flank, not at the valley.
        field=(c*np.exp(2j*t))[40:-40:8]
        orient=(sample(field,-4)+sample(field,4))/2
        phi=.5*np.angle(orient)
        valid=(abs(phi)<np.deg2rad(33))&(abs(orient)>.23)&(low>.055)
        score=contrast**.65*np.clip(width,0,1.3)*np.clip(1+valley,.15,1.1)
        score*=np.clip(1+curvature*.6,.2,1.25)*np.clip(1+shoulder,.4,1.1)
        cont=ndi.gaussian_filter1d(score,.72,axis=0)
        rank=(score*.55+cont*.45)*np.sqrt(abs(orient))*valid
        rank[(valley>.22)&(low>.07)]*=.12
        if paired:
            # Two ridge responses can persist even when the intensity dip is shallow.
            ridge=-ndi.gaussian_filter1d(z,1.15,order=2,axis=1)
            ridge=np.maximum(ridge,0)/(z+.075)
            strength=np.zeros_like(rank)
            for gap in range(5,11):
                left,right=-(gap//2),(gap+1)//2
                weak=np.minimum(sample(z,left),sample(z,right))
                response=np.minimum(sample(ridge,left),sample(ridge,right))
                dip=(weak-z)/(weak+.001)
                pair=response*np.sqrt(np.maximum(0,weak))*np.clip(1+dip,.1,1.2)
                pair*=np.where(dip>.18,.05,1.)
                strength=np.maximum(strength,pair)
            rank=(strength+.35*ndi.gaussian_filter1d(strength,.7,axis=0))
            rank*=np.sqrt(abs(orient))*(abs(phi)<np.deg2rad(38))*(low>.045)
        rank[:,:41]=rank[:,-41:]=0
        yield axis,rank,phi,(width,shoulder,curvature,cont)

def scan(pred,budget,paired):
    proposals=[]
    maps=[]
    for axis,rank,phi,values in features(pred,paired):
        maps.append(np.stack(values))
        for row,line in enumerate(rank):
            for j in find_peaks(line,distance=7,height=.0001)[0]:
                center=np.array([40+8*row,j])[::1-2*axis]
                proposals.append((center,phi[row,j] if not axis else np.pi/2-phi[row,j],axis,line[j]))
    return sorted(proposals,key=lambda p:-p[-1])[:budget],np.array(maps)

def edits(pred,cal,cands):
    coords=np.mgrid[-10:11,-10:11].reshape(2,-1)
    for center,phi,axis,quality in cands:
        n,results=compare(center,phi,axis,cal[int(center[1]>=502)])
        x=n@coords
        along=n[::-1]@(coords*np.array([[-1],[1]]))
        taper=np.clip((9-np.abs(x))/3,0,1)*np.exp(-.5*(along/3.3)**2)
        sl=tuple(slice(i-10,i+11) for i in center)
        patch=pred[sl].ravel()
        bg=np.percentile(patch,10)
        changes=[]
        for score,votes,j in results[:2]:
            off,gap,width,r=bank[j]
            shape=np.exp(-.5*((x-off+gap/2)/width)**2)+r*np.exp(-.5*((x-off-gap/2)/width)**2)
            amp=max(0,np.dot(taper*shape,patch-bg)/np.dot(taper,shape**2))
            changes.append((score if votes>=2 else -np.inf,(taper*(bg+amp*shape-patch)).reshape(21,21)))
        yield sl,taper.reshape(21,21),changes,quality

def reconstruct(pred,items,method):
    # C15 and full use identical scoring, distinct proposal sets.
    order=[]
    for sl,w,changes,q in items:
        score,change=changes[int(method=='dc')]
        if method=='joint':score*=np.clip(q/.1,.25,2)
        if score>0:order.append((score,sl,w,change))
    delta=np.zeros_like(pred)
    wt=np.zeros_like(pred)
    order.sort(key=lambda p:p[0])
    k=len(order)
    for threshold in (.15,.1,.075,.05,.04,.03,.025,.02,.015,.01,.0075,.005,.0025,0):
        while order and order[-1][0]>=threshold:
            _,sl,w,d=order.pop()
            delta[sl]+=d
            wt[sl]+=w
        yield threshold,k-len(order),np.clip(pred+.85*delta/np.maximum(1,wt),0,1)

def split(im,b):
    ans=[]
    for z in profiles(im,b)[:,:17]:
        p=find_peaks(z,prominence=.035,distance=4)[0]
        ans.append(any(i<=8<=j and 5<=j-i<=10 and z[i:j+1].min()<=.8*min(z[i],z[j]) for i,j in zip(p,p[1:])))
    return np.array(ans,bool)

def coverage(a,cands):
    mask=np.zeros((2,N,N),bool)
    for center,_,axis,q in cands:
        y,x=center[::1-2*axis]
        mask[axis,y,x-2:x+3]=True
    return mask[a[0],a[1],(a[2]+a[3])//2]

def audit(pred,raw,gt_path,paired):
    cal=[calibrate(pred,raw,i) for i in (0,1)]
    old=[(*p,1.) for p in propose(pred)]
    new,maps=scan(pred,len(old),paired)
    assert len(new)==len(old)
    print('budget',gt_path.name,len(old),flush=True)
    improved=list(edits(pred,cal,new))
    legacy=[] if paired else list(edits(pred,cal,old))
    # All candidate locations, patches and scores fixed before reference I/O.
    gt=ev.load_grayscale_2d(gt_path)
    a,b,_=sites(gt)
    d=a[3]-a[2]
    def hits(im):return detect(profiles(im,a),d)['hit']
    base=hits(pred)
    neg=split(pred,b)
    widths=[]
    for axis,y,j,_ in b.T:
        z=(gt.T if axis else gt)[y-1:y+2].mean(0)
        widths.append(peak_widths(z,[j],wlen=21)[0][0])
    broad=np.zeros(len(widths),bool)
    broad[np.argsort(widths)[-int(np.ceil(len(widths)/4)):]]=True
    def info(c):
        return maps[c[0],:,(c[1]-40)//8,(c[2]+c[3])//2]
    features_by_group=[np.median(arr,axis=0).tolist() for arr in (info(b)[~broad],info(b)[broad],info(a)[~base])]
    def summary(c):
        h=coverage(a,c)
        return [len(c),h.sum(),(h&~base).sum(),coverage(b,c).sum(),(coverage(b,c)&broad).sum()]
    result=dict(cell=gt_path.stem.split('_')[2],groups=features_by_group,old=summary(old),new=summary(new),
                totals=[len(d),base.sum(),b.shape[1],broad.sum(),neg.sum()],curves={})
    mse=np.mean((pred-gt)**2)
    for method in ('C15','full','dc','joint'):
        if paired and method=='C15':continue
        curve=[]
        for th,count,im in reconstruct(pred,legacy if method=='C15' else improved,method):
            hit=hits(im)
            false=split(im,b)&~neg
            curve.append([th,count,(hit&~base).sum(),(base&~hit).sum(),false.sum(),(false&broad).sum(),
                          10*np.log10(mse/np.mean((im-gt)**2)),((hit&~base)&(d<=6)).sum()])
        result['curves'][method]=curve
    print('DATA',json.dumps(result,default=lambda x:x.item()),flush=True)
def report(paths):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True,parents=True)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    labels=['C15']
    recall=[]
    singles=[]
    for index,path in enumerate(paths):
        data=[json.loads(s[5:]) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.startswith('DATA ')]
        assert [int(d['cell']) for d in data]==list(range(48,56))
        totals=np.array([d['totals'] for d in data])
        print('total',totals.sum(0),'group medians',np.median([d['groups'] for d in data],axis=0).round(4))
        title=('Shoulder','Ridge pair')[index]
        labels.append(title)
        for key in (['old','new'] if not index else ['new']):
            counts=np.array([d[key] for d in data])
            print(key,counts.sum(0),counts[:,2])
            recall.append(100*counts[:,2].sum()/(totals[:,0]-totals[:,1]).sum())
            singles.append(100*counts[:,3].sum()/totals[:,2].sum())
        for method in data[0]['curves']:
            v=np.array([d['curves'][method] for d in data])
            skip=np.zeros_like(v[:,:1]);skip[:,:,0]=1
            v=np.concatenate([skip,v],axis=1)
            allrows=v.sum(0)
            def select(train,limit):
                # Stop at first violation, avoiding nonmonotonic tail selection.
                ok=train[:,4]<=limit*.0025
                return int(np.cumprod(ok).sum()-1)
            fixed=np.where(np.isclose(v[0,:,0],.02))[0][0]
            pooled=select(allrows,totals[:,2].sum())
            cross=np.array([row[select(allrows-row,totals[:,2].sum()-t[2])] for row,t in zip(v,totals)])
            def stats(rows):
                vals=rows.sum(0)
                vals[6]/=len(rows)
                return vals[1:].round(5)
            print(title,method,'fixed',stats(v[:,fixed]),'under cap',v[0,pooled,0],stats(v[:,pooled]),
                  'held out',stats(cross),'th',cross[:,0],'net',cross[:,2]-cross[:,3])
            budget=np.where(allrows[:,1]<=235)[0][-1]
            print('budget <=235',v[0,budget,0],stats(v[:,budget]))
            # Interpolation describes a mixture of rules, not a deployed threshold.
            above=np.flatnonzero(allrows[:,4]>26)
            if len(above):
                j=above[0]
                alpha=(26-allrows[j-1,4])/(allrows[j,4]-allrows[j-1,4])
                print('at 26 interpolated',stats(v[:,j-1]*(1-alpha)+v[:,j]*alpha))
            else:
                print('never reaches 26')
            x=100*allrows[:,4]/totals[:,2].sum()
            y=allrows[:,2]-allrows[:,3]
            label='C15' if method=='C15' else title+' '+method
            axes[1].plot(x,y,'.-',label=label)
    x=np.arange(len(labels))
    for off,r,name in [(-.18,recall,'Missed pairs'),(.18,singles,'Single peaks')]:
        bars=axes[0].bar(x+off,r,.36,label=name)
        axes[0].bar_label(bars,fmt='%.1f')
    axes[0].set_xticks(x,labels)
    axes[0].set_ylim(0,100)
    axes[0].set_title('Candidate coverage (%)')
    axes[0].legend()
    axes[1].set(xlabel='New false splits / single peaks (%)',ylabel='Net pairs recovered',xlim=(-.02,.65))
    axes[1].axvline(.25,ls=':',color='gray')
    axes[1].legend(fontsize=7,ncol=2)
    axes[1].set_title('Pooled threshold sweep')
    fig.tight_layout()
    fig.savefig(OUT/'tradeoff_comparison.png',dpi=145)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ckpt',type=Path)
    parser.add_argument('--summary',type=Path,nargs=2)
    parser.add_argument('--paired',action='store_true')
    args=parser.parse_args()
    if args.summary:return report(args.summary)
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
        audit(pred,tifffile.imread(raw_path).astype(float).reshape(3,3,502,502),gt_path,args.paired)

if __name__=='__main__':
    main()

