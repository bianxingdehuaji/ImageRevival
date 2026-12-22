"""C13: GT-anchored filament diagnostics on existing C12 models."""
from pathlib import Path
import argparse
import importlib
import sqlite3
import sys
import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.morphology import skeletonize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
ev = importlib.import_module("Task4.PI_sLSSIM.3_Ablation_And_Stress_Eval")
from Task4.optical_metrics import compute_fwhm_from_profile as width
OUT = PROJECT_ROOT / "output/Task4/PI_sLSSIM/audit_filaments"
RUNS = {42:(17,26,29,31),123:(94,114,112,113),2026:(100,119,117,118)}
LABELS = ("L1","P2","P5","P7")
COLS = ("ridge_mae","weak_mae","junction_mae","dark_mae","miss_pct","gap_pct",
        "width_err","invalid_pct","pair_pct","dip_err","width_bias")


def sections(img, coords):
    return ndi.map_coordinates(img, coords, order=1).mean(axis=1)


def pairs(gt):
    # Independent scanlines, both axes, always indexed from the reference.
    found = []
    for axis, image in enumerate((gt,gt.T)):
        for y in range(40,len(image)-40,8):
            line = image[y-1:y+2].mean(0)
            peaks = find_peaks(line, prominence=.07, distance=4)[0]
            for l,r in zip(peaks,peaks[1:]):
                if 40 < l < r < len(line)-40 and 5 <= r-l <= 10:
                    dip = 1-line[l:r+1].min()/min(line[l],line[r])
                    if dip >= .25:
                        found.append((axis,y,l,r,dip))
    return np.array(found)


def pair_scores(img, refs):
    scores = []
    for axis,y,l,r,_ in refs:
        y,l,r = int(y),int(l),int(r)
        line = (img.T if axis else img)[y-1:y+2,l-3:r+4].mean(0)
        a = 2 + line[2:5].argmax()
        b = len(line)-5 + line[-5:-2].argmax()
        peak = min(line[a],line[b])
        dip = 1-line[a:b+1].min()/max(peak,1e-6)
        ok = line[a]>line[a-1] and line[b]>line[b+1] and peak>.06 and dip>=.2
        scores.append((ok,dip))
    return np.array(scores)


def anchors(gt):
    smooth = ndi.gaussian_filter(gt,1)
    mask = smooth > np.percentile(smooth,82)
    sk = skeletonize(mask)
    sk[:40] = sk[-40:] = False
    sk[:,:40] = sk[:,-40:] = False
    neighbors = ndi.convolve(sk.astype(int),np.ones((3,3)))
    branch = sk & (neighbors>=4)
    clean = sk & (neighbors==3) & ~ndi.maximum_filter(branch,11)
    gy,gx = np.gradient(smooth)
    a,b,c = [ndi.uniform_filter(t,9) for t in (gx*gx,gy*gy,gx*gy)]
    coherent = np.hypot(a-b,2*c)/(a+b+1e-9)>.6
    y,x = np.where(clean & coherent)
    y,x = y[::4],x[::4]
    theta = .5*np.arctan2(2*c[y,x],a[y,x]-b[y,x])[:,None,None]
    nx,ny = np.cos(theta),np.sin(theta)
    s = np.arange(-12,12.01,.25)[None,None,:]
    t = np.arange(-2,3)[None,:,None]
    coords = np.array([y[:,None,None]+ny*s+nx*t,x[:,None,None]+nx*s-ny*t])
    lines = sections(gt,coords)
    keep = [i for i,line in enumerate(lines) if abs(line.argmax()-48)<=8 and
            len(find_peaks(line,prominence=.06)[0])==1 and width(line) is not None]
    coords = coords[:,keep]
    widths = np.array([width(lines[i]) for i in keep])
    weak = sk & (smooth<=np.percentile(smooth[sk],33.333))
    dark = ndi.maximum_filter(smooth,9)<np.percentile(smooth,50)
    return sk,weak,branch,dark,coords,widths,pairs(gt)


def measure(gt,pred,ref):
    sk,weak,branch,dark,coords,w,paired = ref
    error = abs(gt-pred)
    miss = sk & (ndi.maximum_filter(pred,3)<.7*gt)
    labels,_ = ndi.label(miss,np.ones((3,3)))
    gaps = miss & (np.bincount(labels.ravel())[labels]>=5)
    wp = np.array([width(p) for p in sections(pred,coords)],float)
    scores = pair_scores(pred,paired)
    stats = [error[m].mean() for m in (sk,weak,branch,dark)] + [
        100*miss.sum()/sk.sum(),100*gaps.sum()/sk.sum(),np.nanmean(abs(wp-w)),
        100*np.isnan(wp).mean(),100*scores[:,0].mean(),abs(scores[:,1]-paired[:,4]).mean(),
        np.nanmean(wp-w)]
    assert np.isfinite(stats).all()
    return stats, scores, gaps


def figure(gt,preds,ref,results,cell,split):
    # Pick a missed pair and weak region using only the L1 errors.
    sk,weak,branch,dark,coords,w,paired = ref
    l1 = preds[0]
    scores = results[0][1]
    axis,y,left,right,_ = paired[np.argmax(paired[:,4]-scores[:,1])]
    y,left,right = int(y),int(left),int(right)
    x = (left+right)//2
    wy,wx = np.unravel_index(np.argmax(ndi.uniform_filter(abs(gt-l1)*weak,41)),gt.shape)
    wy,wx = np.clip([wy,wx],40,gt.shape[0]-40)
    fig,ax = plt.subplots(2,6,figsize=(15,5),layout="constrained")
    for row,(cy,cx) in enumerate([(y,x),(wy,wx)]):
        for col,(label,img) in enumerate(zip(("Reference",*LABELS),(gt,*preds))):
            if row==0 and axis:
                img = img.T
            patch = img[cy-40:cy+40,cx-40:cx+40]
            p = ax[row,col]
            p.imshow(patch,cmap="gray",vmin=0,vmax=.65,interpolation="nearest")
            p.axis("off")
            if not row:
                p.set_title(label)
                p.plot([24,56],[40,40],color="orange",lw=.7)
                ax[row,5].plot(np.arange(-16,17),patch[39:42,24:57].mean(0),label=label)
            else:
                m = weak[cy-40:cy+40,cx-40:cx+40]
                yy,xx = np.where(m)
                ax[row,5].scatter(gt[yy+cy-40,xx+cx-40],patch[m],s=6,alpha=.55)
    ax[0,5].set_title("Pair profile (px)")
    ax[0,5].legend(fontsize=7)
    ax[1,5].set_title("Weak ridge: GT vs output")
    ax[1,5].plot([0,.42],[0,.42],"k--",lw=.8)
    fig.suptitle(f"{cell} | {split} | seed 42 | L1 error examples, 80 px crops")
    fig.savefig(OUT/f"{split}_{cell}_comparison.png",dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",type=Path,nargs=12,help="Override 12 study weights in seed-major L1,P2,P5,P7 order")
    args = parser.parse_args()
    torch.backends.cudnn.benchmark=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db=sqlite3.connect((PROJECT_ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    OUT.mkdir(parents=True,exist_ok=True)
    models=[]
    for ids in RUNS.values():
        for rid in ids:
            path=PROJECT_ROOT/db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?",(rid,)).fetchone()[0]
            models.append(ev.load_entry_model(args.ckpt[len(models)] if args.ckpt else path,device))
    for split in ("val","snr_low"):
        samples=ev.discover_task4_samples(ev.resolve_task4_split_dir(PROJECT_ROOT,split))
        for raw_path,gt_path in samples:
            if not gt_path.name.startswith("Microtubules"):
                continue
            gt=ev.load_grayscale_2d(gt_path)
            ref=anchors(gt)
            cell=gt_path.stem.split("_")[2]
            print("GT",split,cell,*(int(m.sum()) for m in ref[:4]),len(ref[5]),len(ref[6]),flush=True)
            raw=ev.align_raw_stack_to_size(ev.load_raw_sim_stack(raw_path,expected_frames=9),*gt.shape)
            for j,seed in enumerate(RUNS):
                preds=[ev.infer_tiled_raised_cosine(m,raw,device=device,psf_sigma_px=cfg["psf_sigma"],
                      input_mode=cfg["input_mode"],frame_equalize=cfg["frame_equalize"])
                       for m,cfg in models[j*4:j*4+4]]
                results=[measure(gt,p,ref) for p in preds]
                if j==0:
                    figure(gt,preds,ref,results,cell,split)
                for tag,(stats,_,_) in zip(LABELS,results):
                    print("DATA",split,cell,seed,tag,*[f"{v:.8g}" for v in stats],flush=True)


if __name__=="__main__":
    main()
