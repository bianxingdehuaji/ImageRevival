"""C19 external BioTISR transfer and full-network line phantom. No training."""
from pathlib import Path
import sys,sqlite3,argparse,time,json
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
import torch,tifffile
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.metrics import structural_similarity
from Task4.prepare_biotisr import ROOT,CELLS
from Task4.PI_sLSSIM.audit_replication import (RUNS,ev,N,calibrate,controls,sites,detect,profiles,
    phantom,dpr_native)
OUT=PROJECT_ROOT/'output/Task4/PI_sLSSIM/audit_external'
LEVELS=(0,.01,.02,.04,.06,.08,.10,.125,.15,.175,.2,.25,.3,.4,.5,.65,.8,1.)
def dpr(pred,w):
    a=next(dpr_native(pred,w,(1,)))
    ratio=len(a)/len(pred)
    a=ndi.gaussian_filter(a,.5*np.sqrt(max(0,ratio**2-1)))
    a=np.maximum(0,ndi.zoom(a,1/ratio,order=3))
    return np.clip(a*((pred.mean()-pred.min())/a.mean())+pred.min(),0,1).astype(np.float32)

def infer(model,cfg,stack,device):
    raw=stack.reshape(9,502,502).astype(np.float32)
    raw=(raw-raw.min())/(raw.max()-raw.min())
    raw=ev.align_raw_stack_to_size(raw,N,N)
    return ev.infer_tiled_raised_cosine(model,raw,device=device,psf_sigma_px=cfg["psf_sigma"],
                      input_mode=cfg["input_mode"],frame_equalize=cfg["frame_equalize"])

def run(pred,stack):
    cal=[calibrate(pred,stack,i) for i in (0,1)]
    ims,counts,mask=controls(pred,cal,.005)
    selected={k:ims[k] for k in ['base','full','dc','geom','fixed','rot1']}
    for w in [4,6]:
        enhanced=dpr(pred,w)
        selected[f'DPR{w}']=enhanced
        if w==4:
            taper=ndi.gaussian_filter(mask.astype(float),1.5)*mask
            selected['local4']=(pred+taper*(enhanced-pred)).astype(np.float32)
    return selected,counts

def splits(rows):
    ans=[]
    for z in rows:
        p=find_peaks(z,prominence=.035,distance=4)[0]
        ans.append(any(i<=8<=j and 5<=j-i<=10 and z[i:j+1].min()<=.8*min(z[i],z[j]) for i,j in zip(p,p[1:])))
    return np.array(ans,bool)

def score(ims,gt):
    a,b,_=sites(gt)
    d=a[3]-a[2]
    def pairs(z):
        det=detect(z,d)
        return np.stack([det[k] for k in ['loose','hit','strict']])
    base=ims['base']
    v0=profiles(base,a)
    n0=profiles(base,b)[:,:17]
    hit=pairs(v0);neg=splits(n0)
    mse=np.mean((base-gt)**2)
    ssim=structural_similarity(gt,base,data_range=1.)
    curves={}
    for key,im in ims.items():
        if key=='base':continue
        v=profiles(im,a);n=profiles(im,b)[:,:17]
        curve=[]
        for alpha in LEVELS if key in ('full','dc','geom','DPR4','DPR6','local4') else (1.,):
            if alpha==0:
                curve.append([0]*9)
                continue
            img=im if alpha==1 else base+alpha*(im-base)
            p=pairs(v if alpha==1 else v0+alpha*(v-v0))
            false=splits(n if alpha==1 else n0+alpha*(n-n0))&~neg
            gain=p&~hit;lost=hit&~p
            curve.append([alpha,gain[1].sum(),lost[1].sum(),false.sum(),
                          10*np.log10(mse/np.mean((img-gt)**2)),
                          structural_similarity(gt,img,data_range=1.)-ssim if alpha==1 else None,
                          p[0].sum()-hit[0].sum(),p[2].sum()-hit[2].sum(),(gain[1]&(d<=6)).sum()])
        curves[key]=curve
    return dict(totals=[len(d),hit[1].sum(),b.shape[1],neg.sum(),-10*np.log10(mse),ssim],curves=curves)

def synthetic(model,cfg,device,seed):
    for simseed in (1801,1802,1803):
        gt,raw,oracle,labels,coords=phantom(simseed)
        pred=infer(model,cfg,raw,device)
        ims,_=run(pred,raw)
        # Exploratory transfer of external pooled risk-matched settings.
        for key,alpha in [('DPR4',.20),('DPR6',.125),('local4',.30),('geom',.65)]:
            ims[key+'Matched']=pred+alpha*(ims[key]-pred)
        def lines(im):return ndi.map_coordinates(im,coords,order=1).mean(1)
        target=lines(gt)
        result={}
        for name,im in ims.items():
            rows=[]
            for d,z,ref in zip(labels,lines(im),target):
                peaks=find_peaks(z,prominence=.012,distance=12)[0]
                loc=(peaks-40)/4
                ok=(len(peaks)==2 and max(abs(loc-[-d/2,d/2]))<=1) if d>0 else len(peaks)>=2
                deep=False
                if len(peaks)>=2:
                    a,b=peaks[:2]
                    deep=z[a:b+1].min()<=.8*min(z[a],z[b])
                rows.append([d,int(ok),int(ok and deep),np.mean((ref-z)**2)])
            v=np.asarray(rows)
            result[name]=[v[v[:,0]>0,1].sum(),v[v[:,0]>0,2].sum(),v[v[:,0]<=0,1].sum(),v[:,3].mean(),
                          *[v[v[:,0]==d,1].sum() for d in range(5,11)]]
        print('SIM',json.dumps(dict(seed=seed,simseed=simseed,res=result)),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=RUNS,default=42)
    p.add_argument('--ckpt',type=Path)
    p.add_argument('--simulate',action='store_true')
    p.add_argument('--cells',type=int,nargs='+',choices=CELLS,default=CELLS)
    p.add_argument('--summary',type=Path,nargs='+')
    p.add_argument('--examples',action='store_true')
    args=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.summary:return report(args.summary)
    torch.backends.cudnn.benchmark=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db=sqlite3.connect((PROJECT_ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    path=PROJECT_ROOT/db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?",(RUNS[args.seed],)).fetchone()[0]
    model,cfg=ev.load_entry_model(args.ckpt or path,device)
    if args.simulate:return synthetic(model,cfg,device,args.seed)
    for cell in args.cells:
        file=f'Microtubules_Cell_{cell:03d}_level_02.tif'
        rawpath=ROOT/'raw'/file
        gtpath=ROOT/'gt'/file
        if not (rawpath.exists() and gtpath.exists()):
            print('missing',cell,flush=True)
            continue
        stack=tifffile.imread(rawpath).astype(float).reshape(3,3,502,502)
        pred=infer(model,cfg,stack,device)
        ims,counts=run(pred,stack)
        gt=ev.load_grayscale_2d(gtpath)
        if args.examples:
            examples(ims,gt,cell)
            continue
        vals=score(ims,gt)
        print('DATA',json.dumps(dict(cell=cell,seed=args.seed,counts=counts,**vals),default=lambda v:v.item()),flush=True)

def examples(ims,gt,cell):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a,b,_=sites(gt)
    hit=lambda im:detect(profiles(im,a),a[3]-a[2])['hit']
    base=hit(ims['base']); full=hit(ims['full']); dprhit=hit(ims['DPR4'])
    fp=lambda im:splits(profiles(im,b)[:,:17])
    cases=[('C17 gain',a,full&~base),('DPR gain only',a,dprhit&~full&~base),
           ('DPR false split',b,fp(ims['DPR4'])&~fp(ims['base']))]
    fig,axs=plt.subplots(3,5,figsize=(12,7),gridspec_kw=dict(width_ratios=[1,1,1,1,1.65]))
    for axes,(title,arr,ok) in zip(axs,cases):
        if not ok.any():
            for ax in axes:ax.axis('off')
            axes[0].text(0,.45,title+' - none')
            continue
        axis,y,l,r=arr[:,ok][:,0]
        x=(l+r)//2
        tiles=[(im.T if axis else im)[y-15:y+16,x-15:x+16] for im in (gt,ims['base'],ims['full'],ims['DPR4'])]
        upper=max(z.max() for z in tiles)
        for ax,z,name in zip(axes,tiles,['Reference','L1','C17','DPR 4 px']):
            ax.imshow(z,cmap='gray',vmin=0,vmax=upper)
            ax.axhline(15,color='orange',lw=.5)
            ax.axis('off')
            ax.set_title(name)
            axes[-1].plot(range(-12,13),z[14:17,3:28].mean(0),label=name)
        axes[-1].legend(fontsize=6)
        axes[-1].set_title(title)
    fig.tight_layout()
    fig.savefig(OUT/f'cell_{cell:03d}_comparison.png',dpi=130)
    plt.close(fig)

def report(paths):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ext={};sim={};cor=[]
    for path in paths:
        for s in path.read_text(encoding='utf-8-sig').splitlines():
            if s.startswith('cal ') and 'sim' not in path.name:cor.append(float(s.split()[-1]))
            if s.startswith(('DATA ','SIM ')):
                row=json.loads(s.split(' ',1)[1])
                if s.startswith('DATA '):ext[row['seed'],row['cell']]=row
                else:sim[row['seed'],row['simseed']]=row['res']
    assert len(ext)==30 and len(sim)==9
    def array(name):
        return np.array([[ext[k,c]['curves'][name] for c in CELLS] for k in RUNS],float)
    totals=np.array([[ext[k,c]['totals'] for c in CELLS] for k in RUNS])
    print('totals',totals[:,:,:4].sum(1),'baseline',totals[:,:,4:].mean(1),'cal',len(cor),np.median(cor),np.sum(np.array(cor)<.03))
    assert np.all(totals[:,:,2]==totals[0,:,2])
    print('cells',totals[0,:,:3].astype(int).tolist())
    def agg(a):
        delta=a[...,1]-a[...,2]
        return np.stack([delta,a[...,3],a[...,4]],-1)
    denom=totals[:,:,2].sum()
    cap=array('full')[:,:,-1,3].sum()
    print('false cap',cap,'/',denom)
    rates={}
    for name in ext[42,1]['curves']:
        x=array(name)
        a=x[:,:,-1]
        print(name,'seeds',a[:,:,[1,2,3,6,7,8]].sum(1).astype(int).tolist(),
              'quality',a[:,:,4:6].mean(1).round(6).tolist(),'net/field',(a[:,:,1]-a[:,:,2]).sum(0).astype(int).tolist())
        if x.shape[2]==1:continue
        values=agg(x)
        pooled=values.sum((0,1))
        pooled[:,2]/=30
        rates[name]=pooled
        # First crossing from zero. Do not extrapolate when max errors fall short.
        for target in (cap,denom*.001,denom*.0025):
            above=np.flatnonzero(pooled[:,1]>target)
            j=above[0] if len(above) else len(pooled)
            lo=pooled[j-1]
            if j<len(pooled):
                f=(target-lo[1])/(pooled[j,1]-lo[1])
                interp=(lo*(1-f)+pooled[j]*f)
            else:interp=lo
            print('cap',round(target,3),LEVELS[j-1],lo.round(6),'mix',interp.round(6))
        # Choose a common strength across seeds on the other nine ROIs.
        chosen=[]
        for i in range(len(CELLS)):
            train=np.arange(len(CELLS))!=i
            errors=values[:,train,:,1].sum((0,1))
            bound=array('full')[:,train,-1,3].sum()
            j=int(np.cumprod(errors<=bound).sum()-1)
            chosen.append(values[:,i,j])
        v=np.stack(chosen)
        print('LOFO',v[:,:,0:2].sum((0,1)),round(v[:,:,2].mean(),6),v[:,:,0].sum(1).astype(int))
    simagg={}
    for name in sim[42,1801]:
        arr=np.array([[sim[k,c][name] for c in (1801,1802,1803)] for k in RUNS])
        val=arr.sum(1)
        val[:,3]=np.sqrt(val[:,3]/3)
        simagg[name]=val
        print('phantom',name,val[:,:6].round(5).tolist())
    fig,axs=plt.subplots(1,3,figsize=(13.2,4.3))
    for label,key in [('C17','full'),('DC','dc'),('Geometry','geom'),('DPR 4','DPR4'),('DPR 6','DPR6'),('Local DPR 4','local4')]:
        v=rates[key]
        axs[1].plot(100*v[:,1]/denom,v[:,0]/3,'.-',label=label)
    for key in ['full','geom','DPR4','DPR6','local4']:
        v=rates[key]
        idx=np.flatnonzero(v[:,1]==cap)[-1] if np.any(v[:,1]==cap) else 0
        axs[1].scatter([100*v[idx,1]/denom],[v[idx,0]/3],s=75,edgecolor='black',facecolor='none',zorder=4)
    axs[1].axvline(100*cap/denom,ls=':',color='black')
    axs[1].set(xlabel='False splits (%)',ylabel='Mean net gain',xlim=(-.001,.042),ylim=(-2,64),title='External strength sweep')
    axs[1].legend(fontsize=7,ncol=2,loc='lower right')
    y=agg(array('full')[:,:,-1])[:,:,0]
    for i,k in enumerate(RUNS):
        axs[0].plot(np.arange(10),y[i],'o-',label=str(k))
    axs[0].legend(fontsize=8)
    axs[0].set(xticks=np.arange(10),xticklabels=CELLS,xlabel='BioTISR field',ylabel='Net pairs recovered',title='Frozen C17 by field')
    for key,title in [('base','L1'),('full','C17'),('dc','DC'),('DPR4Matched','DPR4 20%'),('DPR6Matched','DPR6 12.5%'),('local4Matched','Local DPR4 30%')]:
        axs[2].plot(range(5,11),simagg[key][:,4:].mean(0)/1.35,'o-',label=title)
    axs[2].set(xlabel='True separation (px)',ylabel='Correct peaks (%)',title='Full network on synthetic lines')
    axs[2].legend(fontsize=7,ncol=2)
    fig.tight_layout()
    fig.savefig(OUT/'external_comparison.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':
    main()

