"""C18: frozen C17 replication, phase controls, line-pair tests and DPR."""
from pathlib import Path
import sys,sqlite3,argparse,json
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
import torch,tifffile
import numpy as np
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity
from Task4.PI_sLSSIM.audit_flux import (ev,N,profiles,detect,sites,split,propose,
    scan,compare,calibrate,bank,transfer_proposal,render,TH)
OUT=PROJECT_ROOT/'output/Task4/PI_sLSSIM/audit_replication'
RUNS={42:17,123:94,2026:100}
GAPS=np.arange(5,11)
IND=[np.flatnonzero((bank[:,0]==0)&(bank[:,1]==g))[0] for g in GAPS]

def controls(pred,cal,threshold):
    cands,_=scan(pred,len(list(propose(pred))),True)
    groups={key:[] for key in ['full','dc','rot1','rot2','rot3','geom']}
    # Determine geometry-only gap by the two flanking curvature responses.
    ridges=[]
    for im in (pred,pred.T):
        z=ndi.uniform_filter1d(im,3,axis=0)
        ridges.append(-ndi.gaussian_filter1d(z,1.4,order=2,axis=1)/(z+.075))
    for cand in cands:
        center,phi,axis,q=cand
        n,results=compare(center,phi,axis,cal[int(center[1]>=502)])
        for name,(score,votes,j) in zip(groups,results):
            if votes>=2 and score>0:
                groups[name].append((score*np.clip(q/.1,.25,2),cand,n,j))
        y,x=center[::1-2*axis]
        z=ridges[axis][y]
        j=IND[np.minimum(z[x-GAPS//2],z[x+(GAPS+1)//2]).argmax()]
        groups['geom'].append((q,cand,n,j))
    for rows in groups.values():rows.sort(key=lambda r:-r[0])
    k=sum(p[0]>=threshold for p in groups['full'])
    fixed=[p for p in groups['full'] if p[0]/np.clip(p[1][3]/.1,.25,2)>=.02]
    fixed.sort(key=lambda p:-p[0]/np.clip(p[1][3]/.1,.25,2))
    batches={key:rows[:k] for key,rows in groups.items()}
    batches['fixed']=fixed
    # Fully standalone geometry budget, independent of raw model evidence.
    batches['geom20']=groups['geom'][:round(.2*len(cands))]
    out={'base':pred}
    mask=np.zeros_like(pred,bool)
    for name,rows in batches.items():
        items=[transfer_proposal(pred,c,n,s,j) for s,c,n,j in rows]
        out[name]=render(pred,items,'strip')
        if name=='full':
            for _,sl,*_ in items:mask[sl]=True
    return out,{name:len(rows) for name,rows in batches.items()},mask

def evaluate(images,gt,seed,cell,counts):
    a,b,_=sites(gt)
    d=a[3]-a[2]
    def hits(im):
        r=detect(profiles(im,a),d)
        return np.array([r[k] for k in ('loose','hit','strict')])
    baseline=images['base']
    old=hits(baseline)
    single=split(baseline,b)
    vals={}
    for key,im in images.items():
        h=hits(im)
        gain=(h&~old).sum(1)
        loss=(old&~h).sum(1)
        vals[key]=[counts.get(key,0),*gain,*loss,(split(im,b)&~single).sum(),
                   -10*np.log10(np.mean((im-gt)**2)),structural_similarity(gt,im,data_range=1.),
                   (abs(im-baseline)>1e-4).sum(),(h[1]&~old[1]&(d<=6)).sum(),
                   (h[1]&old[1]).sum(),np.mean(abs(im-gt))]
    print('DATA',json.dumps(dict(seed=seed,cell=cell,base=old.sum(1).tolist(),values=vals),default=lambda v:v.item()),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ckpt',type=Path,nargs=3)
    parser.add_argument('--local',action='store_true')
    parser.add_argument('--dpr',action='store_true')
    parser.add_argument('--simulate',action='store_true')
    parser.add_argument('--summary',type=Path,nargs='+')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.summary:return report(args.summary)
    if args.simulate:return simulate()
    torch.backends.cudnn.benchmark=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db=sqlite3.connect((PROJECT_ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    for i,(seed,rid) in enumerate(RUNS.items()):
        if args.local and seed!=42:continue
        path=PROJECT_ROOT/db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?",(rid,)).fetchone()[0]
        model,cfg=ev.load_entry_model(args.ckpt[i] if args.ckpt else path,device)
        for raw_path,gt_path in ev.discover_task4_samples(ev.resolve_task4_split_dir(PROJECT_ROOT,"val")):
            if not raw_path.name.startswith('Microtubules'):continue
            cell=int(gt_path.stem.split('_')[2])
            raw=ev.align_raw_stack_to_size(ev.load_raw_sim_stack(raw_path,expected_frames=9),N,N)
            pred=ev.infer_tiled_raised_cosine(model,raw,device=device,psf_sigma_px=cfg["psf_sigma"],
                          input_mode=cfg["input_mode"],frame_equalize=cfg["frame_equalize"])
            if args.dpr:
                images=dpr_images(pred)
                counts={}
            else:
                stack=tifffile.imread(raw_path).astype(float).reshape(3,3,502,502)
                cal=[calibrate(pred,stack,i) for i in (0,1)]
                images,counts,mask=controls(pred,cal,TH[cell-48])
                if args.local:
                    images=local_test(pred,images['full'],mask)
                    counts={}
            evaluate(images,ev.load_grayscale_2d(gt_path),seed,cell,counts)


# DPR implementation license
# MIT License
#
# Copyright (c) 2023 biomicroscopy
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Vectorized numerical reproduction of Zhao & Mertz DPR (2023),
# github.com/biomicroscopy/DPR-Resolution_enhancement_with_deblurring_by_pixel_reassignment
# fbe91b94778ca7e4ffe7e7cadde143c2f5cf9dac, Python CPU dpr_update_single.
def dpr_native(im,fwhm,gains):
    from scipy.interpolate import RectBivariateSpline
    h,w=im.shape
    grid=lambda n:np.linspace(-.5,.5,n)
    def interpolate(a):
        spline=RectBivariateSpline(grid(h),grid(w),a)
        return np.pad(np.maximum(0,spline(grid(round(5*h/(fwhm/1.6651))),
                                          grid(round(5*w/(fwhm/1.6651))))),10)
    z=im-im.min()
    radius=int(np.ceil(17*fwhm))
    bg=ndi.minimum_filter(z,size=2*radius+1,mode='nearest')
    signal=interpolate(z)
    a=interpolate((z-bg).astype(float))
    a/=ndi.gaussian_filter(a,10)+1e-5
    grad=[ndi.sobel(a,axis=i)/(a+1e-5) for i in (0,1)]
    for gain in gains:
        axes=[]
        for axis,v in enumerate(grad):
            move=v*(1+.5*gain)
            move[abs(move)>10]=0
            target=np.arange(v.shape[axis]).reshape((-1,1) if axis==0 else (1,-1))+move
            floor=np.floor(target).astype(np.int32)
            axes.append((floor,target-floor))
        (row,fr),(col,fc)=axes
        out=np.zeros_like(signal)
        for j,wr in enumerate([1-fr,fr]):
            for k,wc in enumerate([1-fc,fc]):
                index=(row+j)*out.shape[1]+col+k
                out+=np.bincount(index[10:-10,10:-10].ravel(),
                                 (signal*wr*wc)[10:-10,10:-10].ravel(),
                                 minlength=out.size)[:out.size].reshape(out.shape)
        yield out[10:-10,10:-10]

def dpr_images(pred,local=False):
    images={'base':pred}
    for fwhm in (4,6,8):
        for gain,a in zip((1,2),dpr_native(pred,fwhm,(1,) if local else (1,2))):
            ratio=a.shape[0]/len(pred)
            # Return to the input lattice with antialiasing and the original DC level.
            a=ndi.gaussian_filter(a,.5*np.sqrt(max(0,ratio**2-1)))
            a=ndi.zoom(a,1/ratio,order=3)
            a=np.maximum(0,a)
            a=a*((pred.mean()-pred.min())/a.mean())+pred.min()
            im=np.clip(a,0,1).astype(np.float32)
            images[f'd{fwhm}g{gain}']=im
            if gain==1:
                for level in (.02,.05,.1,.25):
                    images[f'mix{fwhm}_{level}']=pred+level*(im-pred)
    return images

def local_test(pred,full,mask):
    # Same candidate windows. Also scale DPR to exactly match the change norm.
    out={'base':pred,'full':full}
    taper=ndi.gaussian_filter(mask.astype(float),1.5)*mask
    for name,img in dpr_images(pred,True).items():
        if not name.startswith('d'):continue
        delta=taper*(img-pred)
        scale=min(1,np.linalg.norm(full-pred)/max(np.linalg.norm(delta),1e-12))
        for label,alpha in [('local',1),('equal',scale)]:
            out[label+name]=(pred+alpha*delta).astype(np.float32)
    return out


def phantom(seed):
    # Known transverse separations in high-resolution pixels. One test per patch.
    rng=np.random.default_rng(seed)
    gt=np.full((N,N),.025)
    labels=np.tile([0,-1,5,6,7,8,9,10],45)
    rng.shuffle(labels)
    coords=[]
    dy,dx=np.mgrid[-22:23,-22:23]
    for i,d in enumerate(labels):
        row,col=divmod(i,19)
        cy,cx=64+48*row,64+48*col
        theta=rng.choice([0,np.pi/2])+np.deg2rad(rng.uniform(-22,22))
        n=np.array([np.sin(theta),np.cos(theta)])
        t=n[::-1]*[-1,1]
        x=dy*n[0]+dx*n[1]
        y=dy*t[0]+dx*t[1]
        width=2.9 if d<0 else 1.05
        z=np.exp(-.5*((x-max(d,0)/2)/width)**2)
        if d>0:z+=rng.uniform(.65,1)*np.exp(-.5*((x+d/2)/width)**2)
        gt[cy-22:cy+23,cx-22:cx+23]+=z*rng.uniform(.38,.75)*np.exp(-(y/15)**8)
        coords.append(np.array([cy,cx])[:,None,None]+n[:,None,None]*np.arange(-10,10.01,.25)
                      +t[:,None,None]*np.arange(-1,2)[:,None])
    y,x=np.mgrid[:N,:N]
    q=2*np.pi/N*np.array([[176.3,15.7],[101.6,-144.5],[-74.9,-160.]])
    ph=rng.uniform(0,2*np.pi,3)
    stack=[]
    for (a,b),offset in zip(q,ph):
        for j in range(3):
            obj=gt*(1+.8*np.cos(a*y+b*x+offset+2*np.pi*j/3))
            frame=ndi.gaussian_filter(obj,2.65).reshape(502,2,502,2).mean((1,3))
            stack.append(rng.poisson(frame*900)/900+rng.normal(0,.004,frame.shape))
    raw=np.array(stack).reshape(3,3,502,502)
    dc=raw.mean(1)
    ac=(raw*np.exp(-2j*np.pi*np.arange(3)/3)[None,:,None,None]).mean(1)*2
    fields=np.stack([dc,ac.real/np.sqrt(2),ac.imag/np.sqrt(2)],axis=1)
    oracle=(fields,2.65,np.c_[q,.8*np.exp(1j*ph)])
    return gt,raw,oracle,labels,np.stack(coords,axis=1)

def simulate():
    from scipy.signal import find_peaks
    for seed in (1801,1802,1803):
        gt,raw,oracle,labels,coords=phantom(seed)
        # Fixed blurred surrogate, independent of the C17 scoring rules.
        pred=ndi.gaussian_filter(gt,1.9).astype(np.float32)
        auto=[calibrate(pred,raw,i) for i in (0,1)]
        ims,_,_=controls(pred,auto,.005)
        oracle_ims,_,_=controls(pred,[oracle,oracle],.005)
        ims['oracle']=oracle_ims['fixed']
        ims.update({k:v for k,v in dpr_images(pred).items() if k in ['d4g1','d6g1','d8g1','mix6_0.1']})
        def lines(im):return ndi.map_coordinates(im,coords,order=1).mean(1)
        target=lines(gt)
        for name,im in ims.items():
            result=[]
            for d,z,ref in zip(labels,lines(im),target):
                peaks=find_peaks(z,prominence=.012,distance=12)[0]
                loc=(peaks-40)/4
                if d>0:
                    ok=len(peaks)==2 and max(abs(loc-[-d/2,d/2]))<=1
                else:ok=len(peaks)>=2
                deep=False
                if len(peaks)>=2:
                    a,b=peaks[:2]
                    deep=z[a:b+1].min()<=.8*min(z[a],z[b])
                result.append([int(d),int(ok),int(ok and deep),np.mean((ref-z)**2)])
            print('SIM',seed,name,json.dumps(result),flush=True)


def report(paths):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    allresults={}
    for path in paths:
        lines=path.read_text(encoding='utf-8-sig').splitlines()
        records=[json.loads(s[5:]) for s in lines if s.startswith('DATA ')]
        if not records:
            sim={}
            for s in lines:
                if s.startswith('SIM '):
                    _,seed,key,rows=s.split(' ',3)
                    sim.setdefault(key,[]).extend(json.loads(rows))
            for key,rows in sim.items():
                a=np.array(rows)
                assert len(a)==1080
                print('SIM',key,'per gap',*[a[a[:,0]==d,1:3].sum(0).astype(int).tolist() for d in [0,-1,*GAPS]],
                      'totals',a[a[:,0]>0,1:3].sum(0),'rmse',np.sqrt(a[:,3].mean()).round(6))
            continue
        for seed in sorted(set(r['seed'] for r in records)):
            group=[r for r in records if r['seed']==seed]
            assert [r['cell'] for r in group]==list(range(48,56))
            base=np.array([r['values']['base'] for r in group])
            print('seed',seed,'baseline',np.sum([r['base'] for r in group],axis=0),'psnr/ssim',base[:,8:10].mean(0))
            for key in group[0]['values']:
                if key=='base':continue
                a=np.array([r['values'][key] for r in group])
                net=a[:,1:4]-a[:,4:7]
                v=np.r_[a[:,0].sum(),net.sum(0),a[:,[2,5,7]].sum(0),(a[:,8:10]-base[:,8:10]).mean(0),
                        a[:,11].sum(),(a[:,13]-base[:,13]).mean()]
                if key=='full' and 'locald4g1' in group[0]['values']:key='localFull'
                allresults.setdefault(key,{})[seed]=(v,net[:,1],a[:,7])
                print(key,*v[:7].astype(int),*np.round(v[7:],7))
    if 'full' not in allresults or len(allresults['full'])!=3:return
    for key,byseed in allresults.items():
        mat,net,fp=map(np.array,zip(*byseed.values()))
        print('mean',key,*mat.mean(0).round(6),'field',*net.sum(0).astype(int),'fp',int(fp.sum()))
    if 'd4g1' not in allresults:return
    fig,ax=plt.subplots(1,3,figsize=(13,4.8))
    keys=['full','dc','rot1','rot2','rot3','geom']
    x=np.arange(len(keys))
    for i,seed in enumerate(RUNS):
        vals=np.array([allresults[k][seed][0] for k in keys])
        ax[0].bar(x+(i-1)*.25,vals[:,2],.25,label=str(seed))
        ax[1].plot([10,20,30],vals[0,1:4],'-o',label=str(seed))
    ax[0].set_xticks(x,['C17','DC','Rot 1','Rot 2','Rot 3','Geom'],rotation=25)
    ax[0].set_title('Net pairs at 20% dip')
    ax[0].legend(fontsize=8)
    ax[1].set(xticks=[10,20,30],xlabel='Minimum dip (%)',title='C17 net pairs by threshold')
    ax[1].legend(fontsize=8)
    for k in ['full','geom','d4g1','d6g1','d8g1','mix4_0.25','mix6_0.1','mix8_0.05']:
        m=np.mean([v[0] for v in allresults[k].values()],axis=0)
        ax[2].scatter(m[6]+1,m[2],s=42)
        ax[2].annotate(k,(m[6]+1,m[2]),xytext=(3,-13) if k in ('d4g1','mix6_0.1') else (3,5),textcoords='offset points',fontsize=8)
    ax[2].set(xscale='log',xlabel='Mean false splits + 1 (log)',ylabel='Mean net pairs',title='Different postprocessing strengths')
    ax[2].margins(x=.3,y=.22)
    fig.tight_layout()
    fig.savefig(OUT/'replication_comparison.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    main()

