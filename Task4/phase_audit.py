"""BioSR phase fidelity audit. See README for noise assumptions and controls."""
from pathlib import Path
import argparse
import json
import sys
from functools import lru_cache

import cv2
import numpy as np
from scipy.fft import fft2
from scipy.optimize import least_squares
from scipy.special import j1
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from Task4.calibrate_biosr import DATA, PHI, read, fit, shift, project, spatial_fit, metrics
from db.sim_experiment_db import init_sim_db, log_sim_run, log_sim_metric, get_sim_connection

OUT = PROJECT_ROOT / "output" / "Task4" / Path(__file__).stem
XY = {"CCPs": (.70385683536,.76088881191), "Microtubules": (.56910283336,.57104575598)}
MODELS = ("gaussian120", "gaussian_free", "airy120", "airy_free")
CUTOFFS = (.07, .09, .11, .13, .15, .17, .19, .21, .23, .25)
Y,X = np.indices((502,502))
F = np.fft.fftfreq(502)
R = np.hypot(F[:,None], F)
FOLDS = []
for fold in (0,1):
    test = (X//64+Y//64)%2 == fold
    train = cv2.erode((~test).astype("uint8"),np.ones((17,17),"uint8")).astype(bool)
    FOLDS.append((train,test))


@lru_cache(maxsize=12)
def pupil_kernel(cutoff):
    """Incoherent Airy intensity of an unaberrated circular pupil, unit energy."""
    y,x = np.mgrid[-40:41,-40:41]
    z = np.pi*cutoff*np.hypot(y,x)
    amp = np.ones_like(z)
    np.divide(2*j1(z),z,out=amp,where=z>0)
    k = amp**2
    return (k/k.sum()).astype("f")


def airy(g, cutoff):
    return cv2.resize(cv2.filter2D(g,-1,pupil_kernel(cutoff)),(502,502),interpolation=cv2.INTER_AREA)


def phase_data(raw):
    return raw-raw.mean(1,keepdims=True)


def noise(raw):
    z = phase_data(raw)
    power = (abs(fft2(z,norm="ortho"))**2).mean((0,1))
    energy = float(np.mean(z*z))
    bands = [float(power[(R>=lo)&(R<hi)].mean()) for lo,hi in [(.50,.56),(.56,.62),(.62,.68)]]
    return dict(mean=float(raw.mean()), energy=energy, bands=bands,
                ceiling=1-np.mean(bands)/energy, variance=1.5*np.mean(bands))


def solve_phase(c,s,frames,mask,limit,initial):
    """Fit one common modulation amplitude and three phases via sufficient statistics."""
    basis = np.stack([c[mask],-s[mask]]).astype(float)
    gram = basis@basis.T
    target = phase_data(frames[None])[0][:,mask].astype(float)
    chol = np.linalg.cholesky(gram + 1e-10*np.eye(2))
    y = np.linalg.solve(chol,basis@target.T).T
    def residual(p):
        phase = p[1:]+PHI
        q = np.stack([np.cos(phase),np.sin(phase)],1)
        return (p[0]*(q-q.mean(0))@chol-y).ravel()
    if limit <= 1e-6:
        return np.zeros_like(frames), np.zeros(3)
    phi,depth = initial
    start = np.array([limit*depth,phi,phi,phi])
    opt = least_squares(residual,start,bounds=([0]+[phi-np.pi/3]*3,[limit]+[phi+np.pi/3]*3),
                        x_scale=[limit,1,1,1],max_nfev=60)
    angles = opt.x[1:]+PHI
    signal = opt.x[0]*(np.cos(angles)[:,None,None]*c-np.sin(angles)[:,None,None]*s)
    return signal-signal.mean(0),np.degrees(np.roll(opt.x[1:],-1)-opt.x[1:])


def simulate(g,raw,xy):
    shifted = shift(g,xy)
    bg = project(shifted,14.)
    dc = raw.mean(1)
    means = dc.mean(0)
    candidates = {q:airy(shifted,q) for q in CUTOFFS}
    preds = {name:np.empty_like(raw) for name in MODELS}
    logs = []
    for train,test in FOLDS:
        params, pred, base = fit(g,raw,train,xy)
        preds["gaussian120"][:,:,test] = pred[:,:,test]
        def err(q):
            im = candidates[q]
            a,b,d = spatial_fit(im,bg,means,train)
            return np.mean((a*im[train]+b*bg[train]+d-means[train])**2)
        cutoff = min(CUTOFFS,key=err)
        entry = dict(sigma=params["sigma"],cutoff=cutoff,steps=[],carriers=[])
        for i,(k,gain,_,_,phi,depth) in enumerate(params["groups"]):
            entry["carriers"].append(k)
            coord = np.arange(1004,dtype="f")*(2*np.pi/1004)
            angle = np.float32(k[0])*coord+np.float32(k[1])*coord[:,None]
            gc,gs = shifted*np.cos(angle),shifted*np.sin(angle)
            c,s = project(gc,params["sigma"]),project(gs,params["sigma"])
            mod,steps = solve_phase(c,s,raw[i],train,gain,(phi,depth))
            entry["steps"].append(steps.tolist())
            preds["gaussian_free"][i][:,test] = (base[i]+mod)[:,test]
            c,s = airy(gc,cutoff),airy(gs,cutoff)
            a,b,d = spatial_fit(candidates[cutoff],bg,dc[i],train)
            mean = a*candidates[cutoff]+b*bg+d
            u = np.cos(PHI)[:,None,None]*c-np.sin(PHI)[:,None,None]*s
            v = -np.sin(PHI)[:,None,None]*c-np.cos(PHI)[:,None,None]*s
            design = np.stack([u[:,train].ravel(),v[:,train].ravel()],1)
            target = (raw[i]-dc[i])[:,train].ravel().astype(float)
            coef = np.linalg.lstsq(design.T@design,design.T@target,rcond=None)[0]
            phase = np.arctan2(coef[1],coef[0])
            depth = min(1.,np.linalg.norm(coef)/max(a,1e-8))
            pred = mean+a*depth*(np.cos(phase)*u+np.sin(phase)*v)
            preds["airy120"][i][:,test] = pred[:,test]
            mod,_ = solve_phase(c,s,raw[i],train,a,(phase,depth))
            preds["airy_free"][i][:,test] = (mean+mod)[:,test]
        logs.append(entry)
    return preds,logs


def analyze(path,ref):
    g,raw = read(path)
    z = phase_data(raw)
    row = noise(raw)
    if ref is not None:
        gt,other = ref
        if not np.array_equal(gt,g):
            raise ValueError(f"Different GT across levels: {path}")
        ref_z = phase_data(other)
        row["corr08"] = float(np.mean(z*ref_z)/np.sqrt(np.mean(z*z)*np.mean(ref_z*ref_z)))
        row["shift08"] = list(cv2.phaseCorrelate(raw.mean((0,1)),other.mean((0,1)))[0])
    preds,row["folds"] = simulate(g,raw,XY[path.name.split("_")[0]])
    for key,pred in preds.items():
        row[key] = [float(x) for x in metrics(raw,pred)]
    return row


def report():
    """Rebuild paired estimates from the last complete optical audit."""
    groups = {}
    levels = ["02","05","08","04"]
    with get_sim_connection() as conn:
        for kind in XY:
            for level in levels:
                rows = {}
                for m in MODELS:
                    item = conn.execute(
                        "SELECT loss_config FROM sim_runs WHERE model_name=? ORDER BY run_id DESC LIMIT 1",
                        (f"C1-C4 {kind} {level} {m}",)).fetchone()
                    if item is None:
                        raise ValueError("Run the full audit first")
                    batch = json.loads(item[0])
                    if rows and rows.keys() != batch.keys():
                        raise ValueError("Mismatched sample names")
                    for p,r in batch.items():
                        rows.setdefault(p,{}).update(r)
                groups[kind,level] = [rows[p] for p in sorted(rows)]
    rng = np.random.default_rng(42)
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for column,kind in enumerate(XY):
        bars, effects, means, variances = [], [], [], []
        for level in levels:
            rows = groups[kind,level]
            a = np.array([[r["ceiling"]]+[r[m][-1] for m in MODELS] for r in rows])
            f = np.array([[r["bands"][i]/r["energy"] for i in range(3)] for r in rows])
            print(kind,level,len(rows),"ceiling G120 Gfree A120 Afree",a.mean(0).round(5),
                  "noise bands",f.mean(0).round(4))
            b = np.column_stack((a[:,2]-a[:,1],a[:,3]-a[:,1],a[:,4]-a[:,3]))
            boot = b[rng.integers(len(rows),size=(10000,len(rows)))].mean(1)
            ci = np.percentile(boot,[2.5,97.5],axis=0)
            print("  Gphase, PSF, Aphase",b.mean(0).round(5),"CI",ci.round(5).tolist())
            steps = [abs(step) for r in rows for fold in r["folds"] for axis in fold["steps"] for step in axis]
            cuts = [fold["cutoff"] for r in rows for fold in r["folds"]]
            print("  step abs median, cutoff median, endpoint fraction",round(np.median(steps),2),
                  np.median(cuts),round(np.mean(np.isin(cuts,[min(CUTOFFS),max(CUTOFFS)])),3))
            if level != "04":
                means.append([r["mean"] for r in rows])
                variances.append([r["variance"] for r in rows])
                print("  corr08",round(np.mean([r["corr08"] for r in rows]),4),
                      "median shift",round(np.median([np.linalg.norm(r["shift08"]) for r in rows]),3))
            bars.append(a.mean(0))
            effects.append((b.mean(0),ci))
        x,y = np.ravel(means),np.ravel(variances)
        slope,offset = np.polyfit(x-100,y,1)
        print(kind,"var = slope*(mean-100)+offset; R2",slope,offset,
              1-np.var(y-slope*x)/np.var(y))
        ax = axes[0,column]
        values = 100*np.array(bars)
        for i,(label,color) in enumerate(zip(["Gaussian 120°","Airy 120°","Estimated signal share"],
                                             ["#226899","#da6526","#b8c7c4"])):
            ax.bar(np.arange(4)+(i-1)*.24,values[:,[1,3,0][i]],width=.23,color=color,label=label)
        ax.set(title=kind,ylim=(-2,105),ylabel="Phase energy (%)")
        ax.legend(fontsize=8)
        ax = axes[1,column]
        for i,(label,color) in enumerate(zip(["Free steps, Gaussian","Airy vs Gaussian, 120°","Free steps, Airy"],
                                             ["#226899","#da6526","#29886e"])):
            for j,(avg,ci) in enumerate(effects):
                ax.errorbar(j+(i-1)*.19,100*avg[i],yerr=100*np.abs(ci[:,i:i+1]-avg[i]),
                            fmt="o",color=color,capsize=3,label=label if j==0 else None)
        ax.axhline(0,color="gray",lw=.8)
        ax.set_ylabel("Change in phase R² (percentage points)")
        ax.legend(fontsize=8)
        for ax in axes[:,column]:
            ax.set_xticks(range(4),["02","05","08","04 (val)"])
            ax.axvline(2.5,color="gray",ls=":")
    OUT.mkdir(exist_ok=True,parents=True)
    fig.savefig(OUT/"phase_energy_comparison.png",dpi=160)
    plt.close(fig)


def paired_residuals():
    """Recreate held-out Gaussian predictions from saved fit metadata across levels."""
    from Task4.calibrate_biosr import bases
    with get_sim_connection() as conn:
        for kind in XY:
            samples = []
            for level in ("05","08"):
                record = conn.execute(
                    "SELECT loss_config FROM sim_runs WHERE model_name=? ORDER BY run_id DESC LIMIT 1",
                    (f"C1-C4 {kind} {level} gaussian120",)).fetchone()
                samples.append(json.loads(record[0]))
            values = []
            for name in sorted(samples[0]):
                residuals = []
                for level,rows in zip(("05","08"),samples):
                    key = name.replace("05.tif",level+".tif")
                    g,raw = read(DATA/"train/raw"/key)
                    g = shift(g,XY[kind])
                    z = phase_data(raw)
                    err = z.copy()
                    for (train,test),fold in zip(FOLDS,rows[key]["folds"]):
                        for i,k in enumerate(fold["carriers"]):
                            u,v = bases(g,fold["sigma"],k)
                            design = np.stack([u[:,train].ravel(),v[:,train].ravel()],1).astype(float)
                            rhs = z[i][:,train].ravel().astype(float)
                            coef = np.linalg.lstsq(design.T@design,design.T@rhs,rcond=None)[0]
                            err[i][:,test] -= (coef[0]*u+coef[1]*v)[:,test]
                    residuals.append(err)
                a,b = residuals
                values.append(float(np.mean(a*b)/np.sqrt(np.mean(a*a)*np.mean(b*b))))
            print(kind,"05/08 residual correlation (unconstrained amplitudes)",
                  np.mean(values),np.percentile(values,[10,50,90]),"positive",sum(v>0 for v in values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=0,help="Unlogged pilot, cells per class")
    parser.add_argument("--report",action="store_true",help="Read the last completed results without recalibrating")
    parser.add_argument("--paired-residuals",action="store_true",help="Compare residuals using saved carriers")
    args = parser.parse_args()
    if args.paired_residuals:
        paired_residuals()
        return
    if args.report:
        report()
        return
    groups = {}
    for kind in XY:
        paths = sorted((DATA/"train/raw").glob(kind+"*08.tif"))
        for p in paths[:args.limit or None]:
            ref = read(p)
            for level in ["02","05","08"]:
                path = p.with_name(p.name.replace("08.tif",level+".tif"))
                groups.setdefault((kind,level),{})[path.name] = analyze(path,ref)
            print(p.stem,flush=True)
        for p in sorted((DATA/"val/raw").glob(kind+"*.tif"))[:args.limit or None]:
            groups.setdefault((kind,"04"),{})[p.name] = analyze(p,None)
    if not args.limit:
        init_sim_db()
    for (kind,level),rows in groups.items():
        print(kind,level,len(rows),np.mean([[r["ceiling"]]+[r[m][-1] for m in MODELS] for r in rows.values()],0))
        if args.limit:
            continue
        for m in MODELS:
            details = {p:{k:v for k,v in r.items() if (m==MODELS[0] and k not in MODELS) or k==m}
                       for p,r in rows.items()}
            run = log_sim_run(model_name=f"C1-C4 {kind} {level} {m}",task_tag="Task4",
                              loss_config=json.dumps(details,allow_nan=False))
            for name,r in rows.items():
                psnr,ssim,nrmse = r[m][:3]
                log_sim_metric(run_id=run,sample_name=name,eval_split=f"raw_phase_{level}",
                               model_psnr=psnr,model_ssim=ssim,model_nrmse=nrmse)
    if not args.limit:
        report()


if __name__ == "__main__":
    main()
