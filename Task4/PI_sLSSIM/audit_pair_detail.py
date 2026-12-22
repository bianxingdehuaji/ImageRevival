"""C13-2/3/4. Paired GT-locked audit of existing C12 weights. No training."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from Task4.PI_sLSSIM.audit_filaments import anchors, sections, width, ev, RUNS, LABELS

OUT = PROJECT_ROOT / "output/Task4/PI_sLSSIM/audit_pair_detail"
BANDS = [(5,6),(7,8),(9,10),(11,14),(15,20)]


def tensor(image):
    # P7 uses central differences and an unweighted 7x7 structure tensor.
    gy,gx = np.gradient(image)
    a,b,c = [ndi.uniform_filter(q,7) for q in (gx*gx,gy*gy,gx*gy)]
    return .5*np.arctan2(2*c,a-b), np.clip(np.hypot(a-b,2*c)/(a+b+1e-6),0,1)


def angle(a,b):
    return np.rad2deg(abs((a-b+np.pi/2) % np.pi-np.pi/2))


def candidates(gt):
    cells = []
    for axis,img in enumerate((gt,gt.T)):
        for y in range(40,len(img)-40,8):
            line = img[y-1:y+2].mean(0)
            p = find_peaks(line,prominence=.07,distance=4)[0]
            for l,r in zip(p,p[1:]):
                if 40<l<r<len(line)-40 and 5<=r-l<=20:
                    height = min(line[l],line[r])
                    if height>0 and 1-line[l:r+1].min()/height>=.25:
                        cells.append((axis,y,l,r))
    return np.array(cells).T


def peak_indices(cand):
    axis,y,l,r = cand
    xx = np.stack([l,r])
    return np.where(axis,xx,y), np.where(axis,y,xx)


def profiles(image,cand):
    axis,y,l,r = cand
    x = l[:,None]+np.arange(-8,29)
    rows = np.where(axis[:,None],x,y[:,None])
    cols = np.where(axis[:,None],y[:,None],x)
    return sum(image[rows+(1-axis[:,None])*k,cols+axis[:,None]*k] for k in (-1,0,1))/3


def detect(lines,dist,tol=1):
    i = np.arange(len(lines))
    def locate(center):
        pos = center[:,None]+np.arange(-tol,tol+1)
        return center-tol+lines[i[:,None],pos].argmax(1)
    a,b = locate(np.full_like(dist,8)),locate(8+dist)
    x = np.arange(lines.shape[1])
    bottom = np.where((x>=a[:,None]) & (x<=b[:,None]),lines,np.inf).min(1)
    peak = np.minimum(lines[i,a],lines[i,b])
    dark = np.percentile(np.c_[lines[:,:6],lines[i[:,None],dist[:,None]+np.arange(11,17)]],15,axis=1)
    shape = (b>a+1)&(lines[i,a]>lines[i,a-1])&(lines[i,b]>lines[i,b+1])
    dip = (peak-bottom)/np.maximum(peak,1e-6)
    ok = shape & (peak>.06)
    return dict(hit=ok & (dip>=.2), shape=shape, dim=shape&(peak<=.06),
                shallow=ok&(dip<.2), loose=ok&(dip>=.1), strict=ok&(dip>=.3),
                bg=ok & (peak>dark) & ((peak-bottom)>=.2*(peak-dark)),
                peak=peak, valley=bottom, dip=dip)


def pct(x):
    return float(100*np.mean(x)) if x.size else None


def assess(img,gt,ref,context):
    sk,weak,branch,_,coords,w,_ = ref
    cand,theta,coh,base,parallel,valid,contrast = context
    d = cand[3]-cand[2]
    near = d<=10
    out = {}
    lines = profiles(img,cand)
    result = detect(lines,d)
    hit = result["hit"]
    for lo,hi in BANDS:
        mask = (d>=lo)&(d<=hi)
        out[f"d{lo}"] = pct(hit[mask])
        out[f"par{lo}"] = pct(hit[mask&parallel])
    for key in ("hit","loose","strict","shape","dim","shallow","bg"):
        out[key] = pct(result[key][near])
    out["tol2"] = pct(detect(lines,d,2)["hit"][near])
    out["peak_delta"] = float((result["peak"]-base["peak"])[near].mean())
    out["valley_delta"] = float((result["valley"]-base["valley"])[near].mean())
    out["deep"] = pct(hit[near & (base["dip"]>=.45)])
    out["faint"] = pct(hit[near & (base["peak"]<np.median(base["peak"][near]))])
    out["bright"] = pct(hit[near & (base["peak"]>=np.median(base["peak"][near]))])
    predtheta,predcoh = tensor(img)
    err = angle(predtheta,theta)
    for key,m in dict(ridge=valid,weak=valid&weak,strong=valid&~weak,
                      junction=branch&(coh>=.5)).items():
        out[key] = float(err[m].mean()) if m.any() else None
    out["p90"] = float(np.percentile(err[valid],90))
    out["over30"] = pct(err[valid]>30)
    out["lowconf"] = pct(predcoh[valid]<.3)
    out["conf_wrong"] = pct((predcoh[valid]>.7)&(err[valid]>30))
    loc = peak_indices(cand)
    e = err[loc].mean(0)
    for tag,m in {"close":near&parallel,"far":~near&parallel}.items():
        out[tag+"_n"] = int(m.sum())
        out[tag+"_angle"] = float(e[m].mean()) if m.any() else None
        out[tag+"_hit"] = pct(hit[m])
        out[tag+"_good"] = pct(hit[m&(e<=10)])
        out[tag+"_good_n"] = int((m&(e<=10)).sum())
        out[tag+"_bad"] = pct(hit[m&(e>10)])
    local = ndi.maximum_filter(img,3)-ndi.minimum_filter(img,13)
    for threshold in (.6,.7,.8):
        miss = sk & (local<threshold*contrast)
        lab,_ = ndi.label(miss,np.ones((3,3)))
        out[f"gap{int(threshold*10)}"] = pct((np.bincount(lab.ravel())[lab]>=5)[sk]&miss[sk])
    wp = np.array([width(p) for p in sections(img,coords)],float)
    return out,wp,hit,e


def context_for(gt,ref):
    sk,weak,branch,_,coords,w,p = ref
    cand = candidates(gt)
    d = cand[3]-cand[2]
    assert np.array_equal(cand[:,d<=10].T,p[:,:4])
    theta,coh = tensor(gt)
    loc = peak_indices(cand)
    parallel = (coh[loc].min(0)>=.5)&(angle(theta[loc],cand[0]*np.pi/2).max(0)<=25)&(angle(*theta[loc])<=20)
    valid = sk & (coh>=.6) & ~ndi.maximum_filter(branch,11)
    contrast = ndi.maximum_filter(gt,3)-ndi.minimum_filter(gt,13)
    base = detect(profiles(gt,cand),d)
    assert base["hit"][d<=10].all()
    keep=base["hit"]
    print("Excluded wider GT self-check failures:",int((~keep).sum()),file=sys.stderr)
    cand,parallel=cand[:,keep],parallel[keep]
    base={k:v[keep] for k,v in base.items()}
    return cand,theta,coh,base,parallel,valid,contrast


def gallery(gt,imgs,ctx,stats,cell):
    cand,_,_,base,par,_,_ = ctx
    dist=cand[3]-cand[2]
    h0,h7 = stats[0][2],stats[3][2]
    e7 = stats[3][3]
    masks = [(dist<=10)&par&~h7&(e7<=10),(dist<=10)&par&~h7&(e7>10),
             (dist<=10)&par&~h0&h7,(dist<=10)&par&h0&~h7,(dist>10)&par&h7]
    fig,axes=plt.subplots(len(masks),4,figsize=(10,11),layout="constrained")
    for row,mask in enumerate(masks):
        ax=axes[row]
        if not mask.any():
            for p in ax: p.axis("off")
            ax[0].text(0,.5,"No example")
            continue
        idx=np.flatnonzero(mask)[0]
        flip,y,l,r=cand[:,idx]
        for j,(title,img) in enumerate(zip(("GT","L1","P7"),(gt,imgs[0],imgs[3]))):
            raw=img.T if flip else img
            x=(l+r)//2
            patch=raw[y-26:y+27,x-26:x+27]
            ax[j].imshow(patch,cmap="gray",vmin=0,vmax=.6,interpolation="nearest")
            ax[j].scatter([26+l-x,26+r-x],[26,26],s=33,facecolors="none",edgecolors="#ffba38")
            ax[j].set_title(title,fontsize=9)
            ax[j].axis("off")
            ax[3].plot(np.arange(-16,17),patch[25:28,10:43].mean(0),label=title)
        ax[3].set_title(f"d={r-l}px  P7 angle error={e7[idx]:.1f} deg",fontsize=9)
        ax[3].legend(fontsize=7)
    fig.suptitle(f"Cell {cell} | seed 42 | GT peak positions (orange)")
    fig.savefig(OUT/f"cell_{cell}_comparison.png",dpi=120)
    plt.close(fig)


def blur_control():
    """Test whether blurring alone can remove peaks with small orientation errors."""
    for sigma in (0, 1, 1.5, 2):
        rows = []
        for path in sorted((PROJECT_ROOT / "datasets/Task4/val/gt").glob("Microtubules*.tif")):
            gt = ev.load_grayscale_2d(path)
            cand = candidates(gt)
            cand = cand[:, cand[3] - cand[2] <= 10]
            d = cand[3] - cand[2]
            img = ndi.gaussian_filter(gt, sigma)
            hit = detect(profiles(img, cand), d)["hit"]
            t,h = tensor(gt)
            q,_ = tensor(img)
            loc = peak_indices(cand)
            par = ((h[loc].min(0) >= .5) & (angle(t[loc], cand[0]*np.pi/2).max(0) <= 25)
                   & (angle(*t[loc]) <= 20))
            rows.append([pct(hit), pct(hit[par]), angle(t[loc], q[loc])[:,par].mean(),
                         *[pct(hit[(d>=lo)&(d<=hi)]) for lo,hi in BANDS[:3]]])
        assert len(rows) == 8
        print(sigma, np.mean(rows, axis=0))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--ckpt",type=Path,nargs=12,help="Override in seed-major L1 P2 P5 P7 order")
    parser.add_argument("--blur-control", action="store_true", help="Run only GT Gaussian controls")
    args=parser.parse_args()
    if args.blur_control:
        return blur_control()
    OUT.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect((PROJECT_ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    torch.backends.cudnn.benchmark=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
            ctx=context_for(gt,ref)
            d=ctx[0][3]-ctx[0][2]
            raw=ev.align_raw_stack_to_size(ev.load_raw_sim_stack(raw_path,expected_frames=9),*gt.shape)
            results=[]
            for j,seed in enumerate(RUNS):
                preds=[ev.infer_tiled_raised_cosine(m,raw,device=device,psf_sigma_px=cfg["psf_sigma"],
                    input_mode=cfg["input_mode"],frame_equalize=cfg["frame_equalize"])
                       for m,cfg in models[j*4:j*4+4]]
                stats=[assess(img,gt,ref,ctx) for img in preds]
                if split=="val" and j==0:
                    gallery(gt,preds,ctx,stats,gt_path.stem.split("_")[2])
                results.extend(stats)
            common=np.all(np.isfinite([x[1] for x in results]),axis=0)
            for k,(metrics,wp,_,_) in enumerate(results):
                metrics.update(split=split,cell=gt_path.stem.split("_")[2],seed=list(RUNS)[k//4],
                               method=LABELS[k%4],common=int(common.sum()),total=len(common),
                               width=float(abs(wp-ref[5])[common].mean()),
                               counts=[int(((d>=lo)&(d<=hi)).sum()) for lo,hi in BANDS])
                print(json.dumps(metrics,allow_nan=False),flush=True)


if __name__=="__main__":
    main()


