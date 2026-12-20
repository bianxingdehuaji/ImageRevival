"""BioSR GT -> nine native detector frames, train-only and spatial cross-fit tests."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy.fft import fft2
from scipy.optimize import nnls
from skimage.metrics import structural_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from db.sim_experiment_db import log_sim_run, log_sim_metric, init_sim_db

DATA = PROJECT_ROOT / "datasets" / "Task4"
OUT = PROJECT_ROOT / "output" / "Task4" / Path(__file__).stem
PHI = np.arange(3) * (2*np.pi/3)
METHODS = ("train_fixed", "train_rescaled", "dc_only", "crossfit", "legacy_rescaled")
SIGMAS = (1.5, 2., 2.5, 3., 3.5, 4., 5.)
REF = np.array([[16,181], [-148,104], [-165,-77]])
cv2.setNumThreads(1)


def read(path):
    g = tifffile.imread(path.parent.parent / "gt" / path.name).astype("f") / 65535
    a = tifffile.imread(path).astype("f")
    if g.shape != (1004, 1004) or a.shape != (9,502,502):
        raise ValueError(path)
    return g, a.reshape(3,3,502,502)


def project(g, sigma):
    blurred = cv2.GaussianBlur(g, (0,0), sigma)
    return cv2.resize(blurred, (502,502), interpolation=cv2.INTER_AREA)


def shift(g, xy):
    return cv2.warpAffine(g, np.float32([[1,0,xy[0]], [0,1,xy[1]]]), g.shape[::-1],
                          borderMode=cv2.BORDER_REFLECT_101)


def carrier(g, frames, mask, center):
    # Signed order from the three phase steps, correlated with the HR reference.
    z = frames[0] - .5*(frames[1]+frames[2]) - .8660254j*(frames[1]-frames[2])
    product = g * (z*mask).repeat(2,0).repeat(2,1)
    spectrum = np.abs(fft2(product))
    x, y = center % 1004
    roi = spectrum[y-9:y+10, x-9:x+10]
    j, i = np.unravel_index(roi.argmax(), roi.shape)
    # Local DFT avoids zero-padding the entire frame.
    grid = np.linspace(-.75,.75,31)
    kx,ky = center + [i-9,j-9]
    def basis(k):
        return np.exp((-2j*np.pi/1004)*(k+grid[:,None])*np.arange(1004)).astype("complex64")
    fine = np.abs(basis(ky) @ product @ basis(kx).T)
    iy,ix = np.unravel_index(fine.argmax(),fine.shape)
    return np.array([kx+grid[ix],ky+grid[iy]])


def bases(g, sigma, k):
    r = np.arange(1004, dtype="f") * (2*np.pi/1004)
    angle = np.float32(k[0])*r + np.float32(k[1])*r[:,None]
    c, s = project(g*np.cos(angle), sigma), project(g*np.sin(angle), sigma)
    cos, sin = np.cos(PHI).astype("f")[:,None,None], np.sin(PHI).astype("f")[:,None,None]
    return c*cos-s*sin, -s*cos-c*sin


def spatial_fit(dc, bg, observed, mask):
    # Nonnegative in-focus gain, broad unmodulated halo and detector pedestal.
    x = np.stack([dc[mask], bg[mask], np.ones(mask.sum())], axis=1)
    y = observed[mask].astype(float)
    return nnls(x, y)[0]


def fit(g, raw, mask, xy, fixed=None):
    g = shift(g, xy)
    bg = project(g, 14.)
    means = raw.mean(1)
    if fixed is None:
        def error(sigma):
            dc = project(g, sigma)
            y = means.mean(0)
            a,b,c = spatial_fit(dc,bg,y,mask)
            return np.mean((a*dc[mask]+b*bg[mask]+c-y[mask])**2)
        sigma = min(SIGMAS, key=error)
    else:
        sigma = fixed["sigma"]
    dc = project(g, sigma)
    params, pred, base = [], [], []
    for i, frames in enumerate(raw):
        if fixed is None:
            k = carrier(g, frames, mask, REF[i])
            a,b,c = spatial_fit(dc,bg,means[i],mask)
            u,v = bases(g,sigma,k)
            design = np.stack([u[:,mask].ravel(), v[:,mask].ravel()], axis=1).astype(float)
            target = (frames-means[i])[:,mask].ravel().astype(float)
            coef = np.linalg.lstsq(design.T@design, design.T@target, rcond=None)[0]
            phase = np.arctan2(coef[1],coef[0])
            depth = min(1.,np.linalg.norm(coef)/max(a,1e-8))
        else:
            k,a,b,c,phase,depth = fixed["groups"][i]
            u,v = bases(g,sigma,k)
        mean = a*dc+b*bg+c
        base.append(np.broadcast_to(mean, frames.shape))
        pred.append(mean+a*depth*(np.cos(phase)*u+np.sin(phase)*v))
        params.append((list(k),a,b,c,phase,depth))
    return dict(sigma=sigma, groups=params), np.array(pred,dtype="f"), np.array(base,dtype="f")


def calibrate(paths):
    offsets = []
    for path in paths:
        g,raw = read(path)
        xy,_ = cv2.phaseCorrelate(project(g,1.),raw.mean((0,1)))
        offsets.append(xy)
    xy = np.median(offsets,0)*2
    mask = np.zeros((502,502),bool)
    mask[4:-4,4:-4] = True
    fits = [fit(*read(path),mask,xy)[0] for path in paths]
    groups = []
    for i in range(3):
        rows = [p["groups"][i] for p in fits]
        wave = np.mean(np.exp(1j*np.array([r[4] for r in rows])))
        groups.append((np.median([r[0] for r in rows],0).tolist(),
                       *np.median([r[1:4] for r in rows],0),np.angle(wave),
                       np.median([r[5] for r in rows])))
        print("axis",i,"phase concentration",round(abs(wave),3))
    return dict(xy=xy.tolist(),sigma=float(np.median([p["sigma"] for p in fits])),groups=groups)


def predict(g,raw,cal):
    xy = cal["xy"]
    fixed = fit(g,raw,None,xy,cal)[1]
    outputs = {name: np.zeros_like(raw) for name in METHODS}
    outputs["train_fixed"] = fixed
    legacy = []
    for angle in np.arange(3)*np.pi/3:
        k = .19*1004*np.array([np.cos(angle), np.sin(angle)])
        legacy.append(project(g,2.) + .85*bases(g,2.,k)[0])
    y,x = np.indices((502,502))
    for fold in [0,1]:
        test = (x//64+y//64)%2 == fold
        train = cv2.erode((~test).astype("uint8"),np.ones((17,17),"uint8")).astype(bool)
        _, fitted, dc = fit(g,raw,train,xy)
        outputs["crossfit"][:,:,test] = fitted[:,:,test]
        outputs["dc_only"][:,:,test] = dc[:,:,test]
        for i in range(3):
            for name,source in (("train_rescaled",fixed),("legacy_rescaled",legacy)):
                vals = source[i][:,train].ravel().astype(float)
                gain,bias = np.polyfit(vals,raw[i][:,train].ravel(),1)
                outputs[name][i][:,test] = gain*source[i][:,test]+bias
    return outputs


def metrics(raw,pred):
    scale = float(np.ptp(raw))
    d = raw.astype(float)-pred
    rmse = np.sqrt(np.mean(d*d))
    detail = raw-raw.mean(1,keepdims=True)
    phase_r2 = 1-np.mean((d-d.mean(1,keepdims=True))**2)/np.mean(detail**2)
    ss = np.mean([structural_similarity(a,b,data_range=scale) for a,b in
                  zip(raw.reshape(9,502,502),pred.reshape(9,502,502))])
    return [20*np.log10(scale/rmse),ss,rmse/np.std(raw),rmse,
            1-np.mean(d*d)/np.var(raw),phase_r2]


def plot(path, raw, outputs):
    pred = outputs["crossfit"]
    arrays = [raw, outputs["train_fixed"], outputs["dc_only"], pred, raw-pred,
              raw-raw.mean(1,keepdims=True),pred-pred.mean(1,keepdims=True)]
    labels = ["Measured","Train only","DC only","Held-out fit","Residual","Raw modulation","Fit modulation"]
    fig,axes = plt.subplots(9,7,figsize=(16,20))
    lo,hi = np.percentile(raw,[1,99.8])
    lim = np.percentile(abs(arrays[5]),99.5)
    for j,arr in enumerate(arrays):
        axes[0,j].set_title(labels[j])
        for i,img in enumerate(arr.reshape(9,502,502)):
            ax = axes[i,j]
            ax.imshow(img,cmap="gray" if j<4 else "RdBu_r",vmin=lo if j<4 else -lim,vmax=hi if j<4 else lim)
            ax.set_xticks([])
            ax.set_yticks([])
            if not j:
                ax.set_ylabel(f"Dir {i//3+1} / {i%3+1}")
    fig.tight_layout()
    fig.savefig(OUT/f"{path.stem}_comparison.png",dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=0,help="Quick unlogged check per structure")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if not args.limit:
        init_sim_db()
    for kind in ("CCPs","Microtubules"):
        train = sorted((DATA/"train/raw").glob(kind+"*level_05.tif"))
        val = sorted((DATA/"val/raw").glob(kind+"*.tif"))
        if args.limit:
            train,val = train[:args.limit], val[:args.limit]
        print(kind,len(train),len(val))
        cal = calibrate(train)
        print(json.dumps(cal))
        scores = {m:[] for m in METHODS}
        for i,path in enumerate(val):
            g,raw = read(path)
            outputs = predict(g,raw,cal)
            for m in METHODS:
                scores[m].append(metrics(raw,outputs[m]))
            if i==0 and not args.limit:
                plot(path,raw,outputs)
        print("PSNR SSIM std-NRMSE RMSE R2 phase-R2")
        for m,rows in scores.items():
            print(m,np.mean(rows,0).round(4))
            if not args.limit:
                run = log_sim_run(model_name=f"GT2Raw {kind} {m}",task_tag="Task4",
                                  loss_config=json.dumps(dict(protocol=m,train05=cal,
                                      rmse_r2_phase={p.name:r[3:] for p,r in zip(val,rows)})))
                for path,row in zip(val,rows):
                    log_sim_metric(run_id=run,sample_name=path.name,eval_split="raw_val",
                                   model_psnr=float(row[0]),model_ssim=float(row[1]),model_nrmse=float(row[2]))


if __name__ == "__main__":
    main()
