"""C17 frozen inference. All edits and ranking are completed before reading GT."""
from pathlib import Path
import sys,sqlite3,argparse,json
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
import torch,tifffile
import numpy as np
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity
from Task4.PI_sLSSIM.audit_merge_scan import (ev,N,profiles,detect,sites,split,propose,
    scan,compare,calibrate,bank)
from Task4.PI_sLSSIM.audit_filaments import anchors,sections,width
OUT=PROJECT_ROOT/'output/Task4/PI_sLSSIM/audit_flux'
BUDGET=[70,35,28,20,24,8,39,11]
TH=[.005,.005,.0075,.005,.005,.0075,.005,.005]
GRID=np.mgrid[-10:11,-10:11].reshape(2,-1)

def proposal(pred,cal,cand):
    center,phi,axis,quality=cand
    n,res=compare(center,phi,axis,cal[int(center[1]>=502)])
    score,votes,j=res[0]
    if votes<2 or score<=0:return None
    return transfer_proposal(pred,cand,n,score,j)

def transfer_proposal(pred,cand,n,score,j):
    """Apply the frozen C17 geometry to an externally scored double-line template."""
    center,_,_,quality=cand
    off,gap,s,r=bank[j]
    x=n@GRID
    y=n[::-1]@(GRID*np.array([[-1],[1]]))
    sl=tuple(slice(i-10,i+11) for i in center)
    p=pred[sl].ravel()
    bg=np.percentile(p,10)
    w=np.clip((9-abs(x))/3,0,1)*np.exp(-.5*(y/3.3)**2)
    z=x-off
    shape=np.exp(-.5*((z+gap/2)/s)**2)+r*np.exp(-.5*((z-gap/2)/s)**2)
    amp=max(0,np.dot(w*shape,p-bg)/np.dot(w,shape**2))
    change=w*(bg+amp*shape-p)
    # Sample transverse profiles along the predicted tangent.
    tangent=n[::-1]*[-1,1]
    u=np.arange(-9,10,.5)
    coords=10+n[:,None,None]*(u+off)+tangent[:,None,None]*np.arange(-6,7)[None,:,None]
    lines=ndi.map_coordinates(pred[sl],coords,order=1,mode='nearest')
    line=lines[5:8].mean(0)
    def locate(at):
        idx=np.flatnonzero(abs(u-at)<=1)
        return idx[line[idx].argmax()]
    l,h=locate(-gap/2),locate(gap/2)
    mid=l+1+line[l+1:h].argmin()
    peak=min(line[l],line[h])
    valley=line[mid]
    def evidence(v):
        a,b=v[l],v[h]
        return min(a-v[max(l-6,0)],b-v[min(h+6,len(u)-1)],min(a,b)-v[mid])/(peak+.02)
    support=min(evidence(lines[:5].mean(0)),evidence(lines[-5:].mean(0)))
    reliability=np.clip((support+.20)/.35,.08,1)
    # Shift local intensity between a central strip and two narrow ridges.
    # If a near-resolved dip is already present, no extra contrast is needed.
    m=np.clip(u[mid],-.8,.8)
    mass=np.clip((valley-.64*peak)*.76,0,.24*peak)
    fall=np.exp(-.5*(y/2.7)**2)
    take=fall*np.exp(-.5*((z-m)/1.05)**2)
    give=fall*sum(np.exp(-.5*((z-u[k])/1.05)**2) for k in (l,h))
    transfer=mass*(give*take.sum()/give.sum()-take)
    return (score*np.clip(quality/.1,.25,2),sl,w,change,transfer,reliability,score)

def render(pred,items,kind):
    delta=np.zeros_like(pred,dtype=float)
    weight=np.zeros_like(delta)
    for _,sl,w,d,tr,rel,_ in items:
        if kind=='template':
            delta[sl]+=d.reshape(21,21)
            weight[sl]+=w.reshape(21,21)
            continue
        if kind=='flux':
            d=.85*(d-w*d.sum()/w.sum())
        else:
            d=tr*(rel if kind=='guard' else 1)
        # Cap both directions by remaining pixel capacity and rebalance each edit.
        cur=(pred[sl]+delta[sl]).ravel()
        take=np.minimum(np.maximum(-d,0),np.maximum(cur,0))
        give=np.minimum(np.maximum(d,0),np.maximum(1-cur,0))
        total=min(take.sum(),give.sum())
        if total>1e-10:
            delta[sl]+=(total*(give/give.sum()-take/take.sum())).reshape(21,21)
    if kind=='template':delta*=.85/np.maximum(1,weight)
    else:assert abs(delta.sum())<1e-6
    return np.clip(pred+delta,0,1).astype(np.float32)

def audit(pred,raw,path,sensitivity):
    cell=int(path.stem.split('_')[2])
    idx=cell-48
    cal=[calibrate(pred,raw,i) for i in (0,1)]
    old=list(propose(pred))
    images={'base':pred}
    counts={'base':0}
    for name,paired in [('ridge',True),('shoulder',False)]:
        if sensitivity and not paired:continue
        cands,_=scan(pred,len(old),paired)
        items=[v for c in cands if (v:=proposal(pred,cal,c)) is not None]
        print('sites',cell,name,len(items),flush=True)
        def add(key,chosen,kind):
            images[key]=render(pred,chosen,kind)
            counts[key]=len(chosen)
        ranked=sorted(items,key=lambda p:-p[6])
        assert len(ranked)>=BUDGET[idx]
        add(name+'235',ranked[:BUDGET[idx]],'template')
        if not paired:continue
        chosen=sorted([v for v in items if v[0]>=TH[idx]],key=lambda p:-p[0])
        for kind in ['template','flux','strip','guard']:
            add(kind,chosen,kind)
        if sensitivity:
            for factor in (.65,1.25,1.5):
                scaled=[(*p[:4],p[4]*factor,*p[5:]) for p in chosen]
                add('strip'+str(factor),scaled,'strip')
            soft=[(*p[:5],np.sqrt(p[5]),p[6]) for p in chosen]
            add('soft',soft,'guard')
            add('strip235',ranked[:BUDGET[idx]],'strip')
            add('guardSame235',ranked[:BUDGET[idx]],'guard')
            # Compare a single fixed threshold with the C16 fold thresholds.
            add('fixed',sorted([p for p in items if p[6]>=.02],key=lambda p:-p[6]),'strip')
            continue
        best=sorted(chosen,key=lambda v:-v[0]*v[5]*np.max(abs(v[4])))
        add('guard235',best[:BUDGET[idx]],'guard')
        add('guardHalf',best[:len(best)//2],'guard')
    gt=ev.load_grayscale_2d(path)
    a,b,_=sites(gt)
    ref=anchors(gt)
    sk,_,_,_,coords,gtw,_=ref
    def hits(im):return detect(profiles(im,a),a[3]-a[2])['hit']
    before=hits(pred)
    if sensitivity:
        examples(cell,gt,images,a,hits,spoiled=split(images['strip'],b)&~split(pred,b),b=b)
    neg=split(pred,b)
    wp={k:np.array([width(p) for p in sections(im,coords)],float) for k,im in images.items()}
    common=np.all(np.isfinite(list(wp.values())),axis=0)
    region=abs(images['template']-pred)>1e-4
    contrast=ndi.maximum_filter(gt,3)-ndi.minimum_filter(gt,13)
    result={}
    for key,im in images.items():
        after=hits(im)
        false=split(im,b)&~neg
        diff=im-gt
        miss=sk&((ndi.maximum_filter(im,3)-ndi.minimum_filter(im,13))<.7*contrast)
        labs,_=ndi.label(miss,np.ones((3,3)))
        gap=(miss&(np.bincount(labs.ravel())[labs]>=5)).sum()/sk.sum()
        result[key]=[counts[key],(after&~before).sum(),(before&~after).sum(),false.sum(),
                     -10*np.log10(np.mean(diff**2)),structural_similarity(gt,im,data_range=1.),
                     abs(wp[key][common]-gtw[common]).mean(),100*gap,abs(diff[region]).mean(),
                     abs(im.astype(float).sum()-pred.astype(float).sum())/pred.sum()*100,
                     (abs(im-pred)>1e-4).sum(),(after&~before&((a[3]-a[2])<=6)).sum()]
    print('DATA',json.dumps(dict(cell=cell,common=int(common.sum()),results=result),
          default=lambda x:x.item()),flush=True)
def examples(cell,gt,images,a,hits,spoiled,b):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base=hits(images['base'])
    h=hits(images['strip'])
    t=hits(images['template'])
    groups=[('New pair',a,h&~base),('Template only',a,t&~h&~base),('New false split',b,spoiled)]
    fig,axes=plt.subplots(3,5,figsize=(12,7),gridspec_kw={'width_ratios':[1,1,1,1,1.75]})
    for ax,(label,arr,mask) in zip(axes,groups):
        if not mask.any():
            for p in ax:p.axis('off')
            ax[0].text(.05,.5,label+' - none')
            continue
        axis,y,l,r=arr[:,mask][:,0]
        center=(l+r)//2
        for p,name,im in zip(ax,['Reference','L1','C16','Transfer'],[gt,images['base'],images['template'],images['strip']]):
            tile=(im.T if axis else im)[y-15:y+16,center-15:center+16]
            p.imshow(tile,cmap='gray',vmin=0,vmax=.75)
            p.axhline(15,color='orange',lw=.6)
            p.set_title(name)
            p.axis('off')
            ax[-1].plot(range(-12,13),tile[14:17,3:28].mean(0),label=name)
        ax[-1].legend(fontsize=6)
        ax[-1].set_title(label)
    fig.tight_layout()
    fig.savefig(OUT/f'cell_{cell}_comparison.png',dpi=130)
    plt.close(fig)
def report(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=[json.loads(s[5:]) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.startswith('DATA ')]
    assert [d['cell'] for d in data]==list(range(48,56))
    print('common',sum(d['common'] for d in data))
    base=np.array([d['results']['base'] for d in data])
    fig,axes=plt.subplots(1,3,figsize=(12,5),sharey=True)
    names=list(data[0]['results'])
    names.remove('base')
    if 'soft' in names:
        for name in names:
            a=np.array([d['results'][name] for d in data])
            print(name,a.sum(0)[:4],(a[:,1]-a[:,2]).sum(),(a-base).mean(0)[4:10].round(7),a.sum(0)[10:])
        plt.close(fig)
        return
    names=['template','flux','strip','guard','guardHalf','guard235','ridge235','shoulder235']
    labels=['C16 template','Balanced template','Valley transfer','+ continuity','Guarded half','Guarded up to 235','Ridge 235','Shoulder 235']
    print('baseline',base.mean(0).round(7))
    for i,name in enumerate(names):
        a=np.array([d['results'][name] for d in data])
        total=a.sum(0)
        net=a[:,1]-a[:,2]
        print(name,total[:4],net.sum(),net,'delta',(a-base).mean(0)[4:10].round(7),'pixels,near',total[10:],
              'PSNR wins',int((a[:,4]>base[:,4]).sum()))
        for ax,x in zip(axes,[net.sum(),total[3],(a[:,4]-base[:,4]).mean()]):
            bars=ax.barh(i,x,color=['#536784','#536784','#147c77','#147c77','#147c77','#147c77','#bc7236','#bc7236'][i])
            ax.bar_label(bars,fmt='%.3f' if ax==axes[2] else '%.0f',padding=3)
    for ax,label in zip(axes,['Net pairs recovered','New false splits','Mean PSNR change (dB)']):
        ax.set_title(label)
        ax.margins(x=.35)
        ax.spines[['top','right']].set_visible(False)
    axes[2].set_xlim(-.27,.07)
    axes[0].set_yticks(range(len(names)),labels)
    axes[0].invert_yaxis()
    fig.tight_layout()
    OUT.mkdir(exist_ok=True,parents=True)
    fig.savefig(OUT/'quality_comparison.png',dpi=145)
    plt.close(fig)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ckpt',type=Path)
    parser.add_argument('--summary',type=Path)

    parser.add_argument('--sensitivity',action='store_true')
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
        audit(pred,tifffile.imread(raw_path).astype(float).reshape(3,3,502,502),gt_path,args.sensitivity)

if __name__=='__main__':
    main()

