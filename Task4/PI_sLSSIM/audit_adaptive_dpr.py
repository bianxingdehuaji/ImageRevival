"""C20. Frozen, local SIM prediction-based mixing of DPR. No weight updates."""
from pathlib import Path
import argparse,sys,sqlite3,json,time
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
from Task4.PI_sLSSIM.audit_external import (ev,N,RUNS,infer,dpr,calibrate,sites,
    profiles,detect,splits,ROOT,CELLS)
from Task4.prepare_biotisr import HOLDOUT
import numpy as np
import torch,tifffile
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity
OUT=PROJECT_ROOT/'output/Task4/PI_sLSSIM/audit_adaptive_dpr'
STRENGTH=(0,.05,.1,.125,.15,.175,.2,.225,.25,.3,.4,.5,.75,1.)
def hp(x):
    return x-ndi.gaussian_filter(x,6)
def avg(x):
    return ndi.gaussian_filter(x,3)
def maps(pred,change,raw):
    # Opposite-field calibration. Linear SIM projection for L1 and the DPR step.
    yy,xx=np.ogrid[:N,:N]
    alpha={k:np.zeros((502,502)) for k in ('sim','dc','rot')}
    for side in (0,1):
        f,s,params=calibrate(pred,raw,side)
        sl=slice(251,502) if side else slice(251)
        def project(x):
            return hp(ndi.gaussian_filter(x,s).reshape(502,2,502,2).mean((1,3)))
        b=project(pred);v=project(change)
        cross=energy=error=0
        for field in f:
            e=hp(field[0])-b
            cross+=v*e
            energy+=v*v
            error+=e*e
        def mix(x,p,r):
            # Local least squares with partial shrinkage toward fixed mixing.
            den=avg(p)
            reg=avg(r)*.12+1e-9
            return np.clip((avg(x)+.2*reg)/(den+reg),0,.6)
        alpha['dc'][:,sl]=mix(cross,energy,error)[:,sl]
        ac=acrot=power=res=resrot=0
        for j,(field,(ky,kx,g)) in enumerate(zip(f,params)):
            wave=g/np.sqrt(2)*np.exp(1j*(ky.real*yy+kx.real*xx))
            a=project(pred*wave)
            w=project(change*wave)
            obs=hp(field[1]+1j*field[2])
            e=obs-a
            wrong=obs*np.exp((1 if j!=1 else -1)*2j*np.pi/3)-a
            ac+=(w.conj()*e).real
            acrot+=(w.conj()*wrong).real
            power+=abs(w)**2
            res+=abs(e)**2
            resrot+=abs(wrong)**2
        alpha['sim'][:,sl]=mix(cross+ac,energy+power,error+res)[:,sl]
        alpha['rot'][:,sl]=mix(cross+acrot,energy+power,error+resrot)[:,sl]
    return {k:ndi.zoom(ndi.gaussian_filter(a,1),2,order=1).astype(np.float32) for k,a in alpha.items()}

def evaluate(pred,gt,step,six,weights):
    a,b,_=sites(gt)
    gap=a[3]-a[2]
    def pair(z):
        d=detect(z,gap)
        return np.stack([d[k] for k in ('loose','hit','strict')])
    pa=profiles(pred,a);pb=profiles(pred,b)[:,:17]
    good=pair(pa);false=splits(pb)
    ss=structural_similarity(gt,pred,data_range=1.)
    err=pred-gt
    mse=np.mean(err**2)
    # GT oracle only used here for evaluation, after computing all mixing maps.
    power=ndi.gaussian_filter(step**2,6)
    oracle=np.clip(-ndi.gaussian_filter(err*step,6)/(power+1e-10),0,.6)
    grid=np.s_[16:-16:12,16:-16:12]
    act=power[grid]>np.median(power[grid])
    def sampled(z):return z[grid][act]
    target=sampled(oracle)
    diag={}
    for k,m in weights.items():
        x=sampled(m)
        diag[k]=[float(spearmanr(x,target).statistic),x.mean(),np.mean(abs(x-target)),
                 np.mean(abs(.2-target)),np.std(x)]
    # C20-1: classify structures with fixed criteria from the L1 output.
    low=detect(pa,gap)['dip']
    width=pb[:,5:12].min(1)/np.maximum(pb[:,8],1e-6)
    defs=[(gap<=6),(gap>=7)&(gap<=8),gap>=9,low<.1,(low>=.1)&(low<.2)]
    curves={}
    counts={}
    for k,delta in [('fixed4',step),('fixed6',six)]+[(key,step*value) for key,value in weights.items()]:
        da=profiles(delta,a);db=profiles(delta,b)[:,:17]
        scale=1 if k.startswith('fixed') else .2
        curve=[]
        maxmix=1 if scale==1 else .3
        for strength in STRENGTH:
            if strength>maxmix:break
            if not strength:
                curve.append([0]*8)
                continue
            factor=strength/scale
            p=pair(pa+factor*da)
            fp=splits(pb+factor*db)&~false
            gain=p[1]&~good[1];loss=~p[1]&good[1]
            chosen=strength==(.125 if k=='fixed6' else .2)
            ds=structural_similarity(gt,pred+factor*delta,data_range=1.)-ss if chosen else None
            curve.append([strength,gain.sum(),loss.sum(),fp.sum(),
                          10*np.log10(mse/np.mean((err+factor*delta)**2)),ds,
                          p[0].sum()-good[0].sum(),p[2].sum()-good[2].sum()])
            if chosen or (strength==1 and k=='fixed4'):
                counts[k+str(strength)]=[[int((gain&m).sum()),int((~good[1]&m).sum())] for m in defs]+[
                    [int((fp&m).sum()),int(m.sum())] for m in (width>=.65,width<.65)]
        curves[k]=curve
    return dict(base=[len(gap),good[1].sum(),b.shape[1],false.sum()],diag=diag,counts=counts,curves=curves)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=RUNS,default=42)
    parser.add_argument('--ckpt',type=Path)
    parser.add_argument('--holdout',action='store_true')
    parser.add_argument('--cells',nargs='+',type=int)
    parser.add_argument('--spatial-control',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.holdout and args.spatial_control:parser.error('Spatial diagnostics are development-only')
    torch.backends.cudnn.benchmark=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db=sqlite3.connect((PROJECT_ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    path=PROJECT_ROOT/db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?",(RUNS[args.seed],)).fetchone()[0]
    model,cfg=ev.load_entry_model(args.ckpt or path,device)
    cells=HOLDOUT if args.holdout else CELLS
    for cell in args.cells or cells:
        assert cell in cells
        file=f'Microtubules_Cell_{cell:03d}_level_02.tif'
        deadline=time.monotonic()+1800
        while not all((ROOT/sub/file).is_file() and (ROOT/sub/file).stat().st_size>=n
                      for sub,n in [('gt',1004*1004*4),('raw',502*502*18)]):
            if time.monotonic()>deadline:raise FileNotFoundError(file)
            time.sleep(4)
        stack=tifffile.imread(ROOT/'raw'/file).astype(float).reshape(3,3,502,502)
        pred=infer(model,cfg,stack,device)
        step=dpr(pred,4)-pred
        if not args.spatial_control:six=dpr(pred,6)-pred
        weights=maps(pred,step,stack)
        gt=ev.load_grayscale_2d(ROOT/'gt'/file)
        if args.spatial_control:
            spatial_control(pred,gt,step,weights,cell)
            continue
        result=evaluate(pred,gt,step,six,weights)
        print('DATA',json.dumps(dict(seed=args.seed,cell=cell,**result),default=lambda x:x.item()),flush=True)

def spatial_control(pred,gt,step,weights,cell):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a,b,_=sites(gt)
    def hits(im):return detect(profiles(im,a),a[3]-a[2])['hit']
    def false(im):return splits(profiles(im,b)[:,:17])
    mix=weights['sim']
    init=hits(pred)
    orig=false(pred)
    mse=np.mean((pred-gt)**2)
    ss=structural_similarity(gt,pred,data_range=1.)
    scores={}
    for name,x in [('map',mix),('mean',mix.mean()),('shift',np.roll(mix,(502,502),(0,1))),
                   ('norm',np.linalg.norm(mix*step)/np.linalg.norm(step))]:
        z=pred+x*step
        scores[name]=[int(hits(z).sum()-init.sum()),int((false(z)&~orig).sum()),
                      float(10*np.log10(mse/np.mean((z-gt)**2))),
                      float(structural_similarity(gt,z,data_range=1.)-ss),float(np.mean(x))]
    print('CTRL',json.dumps(dict(cell=cell,scores=scores)),flush=True)
    if cell in [1,25,55]:
        oracle=np.clip(ndi.gaussian_filter((gt-pred)*step,6)/(ndi.gaussian_filter(step*step,6)+1e-10),0,.6)
        fig,axes=plt.subplots(2,3,figsize=(11,7))
        for i,(ax,im,title) in enumerate(zip(axes.flat,[pred,pred+.2*step,pred+mix*step,weights['dc'],mix,oracle],
                    ['L1','Fixed DPR 20%','Adaptive mixture','DC weight','SIM weight','Reference fit (diagnostic)'])):
            view=ax.imshow(im[310:694,310:694],vmin=0,vmax=.6,cmap='gray' if i<3 else 'viridis')
            ax.set_title(title)
            ax.axis('off')
        fig.subplots_adjust(right=.90,hspace=.15,wspace=.08)
        fig.colorbar(view,cax=fig.add_axes([.91,.12,.016,.34]))
        fig.savefig(OUT/f'cell_{cell:03d}_comparison.png',dpi=140)
        plt.close(fig)

if __name__=='__main__':
    main()

