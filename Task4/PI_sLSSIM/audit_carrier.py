"""C21. Frozen, local SIM prediction-based mixing of DPR. No weight updates."""
from pathlib import Path
import argparse,sys,sqlite3,json
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
from Task4.PI_sLSSIM.audit_external import (ev,N,RUNS,infer,dpr,calibrate,sites,
    profiles,detect,splits,ROOT,CELLS)
from Task4.prepare_biotisr import HOLDOUT
import numpy as np
import torch,tifffile
from scipy import ndimage as ndi

def hp(x):
    return x-ndi.gaussian_filter(x,6)
def avg(x):
    return ndi.gaussian_filter(x,3)
def maps(pred,change,calibrations,fixed):
    diagnostics=[]
    # Opposite-field calibration. Linear SIM projection for L1 and the DPR step.
    yy,xx=np.ogrid[:N,:N]
    alpha={k:np.zeros((502,502)) for k in ('sim','dc','rot')}
    for side in (0,1):
        f,s,params=calibrations[side]
        fit=slice(0,238) if side else slice(264,502)
        test=slice(264,490) if side else slice(12,238)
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
            if fixed:
                ky,kx=Q[j]*2*np.pi/N
                carrier=np.exp(1j*(ky*yy+kx*xx))
                t=ndi.gaussian_filter(pred*carrier,s).reshape(502,2,502,2).mean((1,3))[:,fit]
                r=(field[1]+1j*field[2])[:,fit]*np.sqrt(2)
                t=t-t.mean()
                g=np.vdot(t,r-r.mean())/np.vdot(t,t).real
            wave=g/np.sqrt(2)*np.exp(1j*(ky.real*yy+kx.real*xx))
            a=project(pred*wave)
            w=project(change*wave)
            obs=hp(field[1]+1j*field[2])
            u=a[12:-12,test]
            btest=obs[12:-12,test]
            corr=abs(np.vdot(a[:,fit],obs[:,fit]))/(np.linalg.norm(a[:,fit])*np.linalg.norm(obs[:,fit])+1e-12)
            skill=1-np.mean(abs(u-btest)**2)/np.mean(abs(btest)**2)
            diagnostics.append([corr,skill])
            if fixed and corr<.05:
                continue
            e=obs-a
            wrong=obs*np.exp((1 if j!=1 else -1)*2j*np.pi/3)-a
            ac+=(w.conj()*e).real
            acrot+=(w.conj()*wrong).real
            power+=abs(w)**2
            res+=abs(e)**2
            resrot+=abs(wrong)**2
        alpha['sim'][:,sl]=mix(cross+ac,energy+power,error+res)[:,sl]
        alpha['rot'][:,sl]=mix(cross+acrot,energy+power,error+resrot)[:,sl]
    return {k:ndi.zoom(ndi.gaussian_filter(a,1),2,order=1).astype(np.float32) for k,a in alpha.items()},diagnostics

# Median by direction of the 60 C20 development calibrations with corr > .05.
Q=np.array([[32.08,-167.165],[160.36,-56.02],[129.575,111.075]])
GRID=(.05,.075,.10,.125,.15,.175,.20,.225,.25,.30)

def score(pred,gt,step,six,weights,old):
    a,b,_=sites(gt)
    d=a[3]-a[2]
    z=profiles(pred,a)
    n=profiles(pred,b)[:,:17]
    neg=splits(n)
    ref=detect(z,d)
    deep=ref['dip']<.1
    def hit(v):
        j=np.arange(len(v))[:,None]
        l=v[:,7:10].argmax(1)
        r=v[j,7+d[:,None]+np.arange(3)].argmax(1)
        h=detect(v,d)['hit']
        return h,h&(abs(l-r)<=1)&deep
    err=np.mean((pred-gt)**2)
    sim=weights['sim']*step
    global_step=step*np.sqrt(np.sum(sim**2)/np.sum(step**2))
    curves={}
    for k,delta in dict(f4=step,f6=six,glob=global_step,old=old['sim']*step,
                        **{name:w*step for name,w in weights.items()}).items():
        da=profiles(delta,a)
        db=profiles(delta,b)[:,:17]
        rows=[]
        for level in GRID:
            t=level if k.startswith('f') else level/.2
            h,new=hit(z+t*da)
            fp=(splits(n+t*db)&~neg).sum()
            lost=(ref['hit']&~h).sum()
            rows.append([new.sum(),lost,fp,(new&(d<=6)).sum(),h.sum()-ref['hit'].sum(),
                         10*np.log10(err/np.mean((pred+t*delta-gt)**2))])
        curves[k]=rows
    # Independent per-profile hindsight choices. No physical image or FP guarantee.
    oracle={}
    for name,w in [('4',step),('6',six)]:
        dz=profiles(w,a)
        h=np.logical_or.reduce([hit(z+t*dz)[1] for t in np.arange(.025,.601,.025)])
        oracle[name]=[h.sum(),(h&(d<=6)).sum()]
    return dict(base=[len(n),deep.sum(),(deep&(d<=6)).sum()],oracle=oracle,curves=curves)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=RUNS,default=42)
    parser.add_argument('--ckpt',type=Path)
    parser.add_argument('--cells',type=int,nargs='+')
    args=parser.parse_args()
    torch.backends.cudnn.benchmark=True
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    db=sqlite3.connect((PROJECT_ROOT/'db/sim_experiments.db').as_uri()+'?mode=ro',uri=True)
    path=PROJECT_ROOT/db.execute('SELECT ckpt_path FROM sim_runs WHERE run_id=?',(RUNS[args.seed],)).fetchone()[0]
    model,cfg=ev.load_entry_model(args.ckpt or path,device)
    for cell in args.cells or [*CELLS,*HOLDOUT]:
        assert cell in (*CELLS,*HOLDOUT)
        file=f'Microtubules_Cell_{cell:03d}_level_02.tif'
        raw=tifffile.imread(ROOT/'raw'/file).astype(float).reshape(3,3,502,502)
        pred=infer(model,cfg,raw,device)
        step=dpr(pred,4)-pred
        six=dpr(pred,6)-pred
        calibrations=[calibrate(pred,raw,side) for side in (0,1)]
        old,pre=maps(pred,step,calibrations,False)
        weights,post=maps(pred,step,calibrations,True)
        gt=ev.load_grayscale_2d(ROOT/'gt'/file)
        result=score(pred,gt,step,six,weights,old)
        print('DATA',json.dumps(dict(seed=args.seed,cell=cell,pre=pre,post=post,**result),default=lambda x:x.item()),flush=True)

if __name__=='__main__':
    main()
