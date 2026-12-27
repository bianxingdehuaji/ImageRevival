"""Frozen BioTISR reevaluation. No weights or images written."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import tifffile
from scipy import fft
from scipy.ndimage import uniform_filter
from c33_oe import c, source, save, digest
from Task4.prepare_biotisr import CELLS, HOLDOUT, DUPLICATES
from Task4.PI_sLSSIM import audit_weekly_report_suppl as w, run_c27_biosr4 as b
from Task4.PI_sLSSIM import run_c31_broadnet as mw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROOT = PROJECT_ROOT/"datasets/Task4/external_biotisr"
OUT = PROJECT_ROOT/"output/Task4/PI_sLSSIM/archive_records/c34"
PROTOCOL = PROJECT_ROOT/"log/2026-12-26_Task4_C34_BioTISR_protocol.md"
CORE = {"black":0,"wf":0,"full9":136,"two_stage":138}
for eq in (1,0):
    for gate in (1,0):
        for rid in (140,139):
            CORE[f"r{rid}_e{eq}g{gate}"]=rid
EXTRA = {f"r{i}":i for i in (162,165,166,167,168,169,173)}


def filename(i):
    return f"Microtubules_Cell_{i:03d}_level_02.tif"


def manifest():
    ids=sorted(set(CELLS)|set(HOLDOUT))
    assert len(ids)==54 and len(set(CELLS))==10 and len(set(HOLDOUT))==44
    rows={}
    for sub in ("raw","gt"):
        folder=ROOT/sub
        paths={folder/filename(i) for i in ids}
        assert paths.issubset(set(folder.glob("*.tif")))
        def sha(i):
            return hashlib.sha256(tifffile.imread(folder/filename(i)).tobytes()).hexdigest()
        for i in ids:
            row=rows.setdefault(i,dict(file=filename(i),cell=i,c20=i in HOLDOUT,sorted44=i in ids[10:]))
            row[sub+"_sha"]=sha(i)
        assert len({r[sub+"_sha"] for r in rows.values()})==54
        for i,owner in DUPLICATES.items():
            if (folder/filename(i)).exists():
                assert sha(i)==rows[owner][sub+"_sha"]
    return list(rows.values())


def bounds(x):
    return np.percentile(np.maximum(x,0),[1,99.9]).tolist()


def stretch(x,limits):
    lo,hi=limits
    if hi-lo<=1e-10:
        return np.zeros_like(x)
    return np.clip((x-lo)/(hi-lo),0,1).astype(np.float32)


def sim(x,y):
    # Equivalent to skimage SSIM defaults: 7x7, sample covariance, 3px border.
    x=x.astype(np.float64)
    y=y.astype(np.float64)
    def avg(v):
        return uniform_filter(v,size=7)
    a,d=avg(x),avg(y)
    p=a*a+d*d
    norm=49/48
    num=(2*a*d+.0001)*(2*norm*(avg(x*y)-a*d)+.0009)
    den=(p+.0001)*(norm*(avg(x*x)+avg(y*y)-p)+.0009)
    return float((num/den)[3:-3,3:-3].mean())


def pixels(x,y,prefix):
    mse=float(np.mean((x-y)**2,dtype=np.float64))
    return {prefix+"psnr":float(-10*np.log10(max(mse,1e-12))),prefix+"ssim":sim(x,y),
            prefix+"rmse":mse**.5}


def band(x):
    n=x.shape[0]
    win=np.hanning(n).astype(np.float32)
    r=np.hypot(fft.fftfreq(n)[:,None],fft.fftfreq(n))
    f=fft.fft2((x-x.mean())*win[:,None]*win[None,:])
    return f[(r>=.22)&(r<=.34)]


def cosine(x,y):
    den=np.linalg.norm(x.ravel())*np.linalg.norm(y.ravel())
    if den<=1e-12:
        return None
    return float(np.vdot(x,y).real/den)


def metrics(x,gt,wf,ctx):
    lim=bounds(x)
    z=stretch(x,lim)
    y=ctx["y"]
    fwhm=[]
    for line in ctx["profiles"]:
        pair=[w.compute_fwhm_from_profile(w.sample_profile_1d(v,line["ys"],line["xs"]),step_px=.25)
              for v in (z,y)]
        if all(a is not None and 1<a<15 for a in pair):
            fwhm.append(pair)
    fw,gw=map(float,np.median(fwhm,axis=0)) if fwhm else (None,None)
    return dict(**pixels(x,ctx["old"],"old_"),**pixels(z,y,""),
                pearson=cosine(x-x.mean(),gt-gt.mean()),band=cosine(band(x),ctx["band"]),
                fg_rmse=float(np.sqrt(np.mean((z[ctx["fg"]]-y[ctx["fg"]])**2))),
                xlim=lim,ylim=ctx["ylim"],rse=float(w.compute_squirrel_rse_and_r2(z,wf,2.)[0]),
                model_fwhm_px=fw,gt_fwhm_px=gw,profiles=len(fwhm))


@torch.inference_mode()
def predict(m,feat):
    device="cuda"
    n=feat.shape[-1]
    starts=list(range(0,n-255,224))
    if starts[-1]!=n-256:
        starts.append(n-256)
    coords=[(i,j) for i in starts for j in starts]
    out=np.zeros((n,n),np.float32)
    wt=np.zeros_like(out)
    psf=b.make_psf_channel(256,256)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for idx in range(0,len(coords),3):
            loc=coords[idx:idx+3]
            tiles=np.stack([np.concatenate((feat[:,i:i+256,j:j+256],psf)) for i,j in loc])
            tensor=torch.from_numpy(tiles).to(device,memory_format=torch.channels_last)
            pred=m(tensor)
            if isinstance(pred,(tuple,list)):
                pred=pred[0]
            for (i,j),v in zip(loc,pred[:,0].float().cpu().numpy()):
                out[i:i+256,j:j+256]+=v
                wt[i:i+256,j:j+256]+=1
    assert wt.min()>0
    return np.clip(out/wt,0,1)


def features(name,arm,raw):
    if name in ("full9","two_stage"):
        f=b.compute_arm_hr_feature(arm,raw)
        return np.repeat(f,9,axis=0) if len(f)==1 else f
    if name.startswith(("r139_","r140_")):
        return w.build_stem_feat(raw,"e1" in name,"g1" in name)
    if name in ("r162","r165"):
        return mw.compute_arm_feature(arm,raw)
    return c.adapt_feature_for_arm(arm,c.compute_arm_raw_feature(c.get_cache_key(arm),raw))


def evaluate(group,jobs):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(.16)
    manifest_rows=manifest()
    order=sorted(manifest_rows,key=lambda r:r["c20"])
    models={}
    provenance={}
    for rid in sorted(set(jobs.values())-{0}):
        name,p=source(rid)
        ck=torch.load(p,map_location="cpu",weights_only=True)
        arm=ck["arm"]
        m=(b if rid<150 else c).build_model(arm)
        m.load_state_dict(ck["model_state_dict"])
        models[rid]=(arm,m.eval().to("cuda",memory_format=torch.channels_last))
        provenance[rid]=dict(name=name,sha=digest(p))
    record=OUT/f"{group}_fields.json"
    data=dict(jobs=jobs,source=provenance,manifest=manifest_rows,protocol=digest(PROTOCOL),
              code=digest(Path(__file__)),rows=[])
    if record.exists():
        prev=json.loads(record.read_text(encoding="utf8"))
        for k in ("jobs","source","manifest","protocol","code"):
            assert prev[k]==json.loads(json.dumps(data[k])),k
        data=prev
    for idx,r in enumerate(order):
        if idx<len(data["rows"]):
            assert data["rows"][idx]["cell"]==r["cell"]
            continue
        start=time.time()
        raw=tifffile.imread(ROOT/"raw"/r["file"])
        gt=tifffile.imread(ROOT/"gt"/r["file"]).astype(np.float32)
        wf=c.align_raw_stack_to_size(c.norm_raw_01(raw),*gt.shape).mean(0)
        ylim=bounds(gt)
        y=stretch(gt,ylim)
        ctx=dict(y=y,ylim=ylim,old=c.norm_gt_01(gt),fg=y>=np.percentile(y,90),
                 band=band(gt),profiles=w.find_representative_filament_profiles(y,num_profiles=6))
        scores={}
        last_key=None
        for name,rid in jobs.items():
            if rid==0:
                x=wf if name=="wf" else np.zeros_like(gt)
            else:
                arm,m=models[rid]
                key=name.split("_")[-1]
                if key!=last_key:
                    feat=features(name,arm,raw)
                    last_key=key
                x=predict(m,feat)
            v=metrics(x,gt,wf,ctx)
            if idx>=10:
                if "fixed" not in data:
                    data["fixed"]={k:{lim:np.median([u["scores"][k][lim] for u in data["rows"][:10]],axis=0).tolist()
                                       for lim in ("xlim","ylim")} for k in jobs}
                cal=data["fixed"][name]
                v.update(pixels(stretch(x,cal["xlim"]),stretch(gt,cal["ylim"]),"fixed_"))
            scores[name]=v
        data["rows"].append(dict(**r,scores=scores))
        save(record,data)
        print(group,idx+1,r["cell"],round(time.time()-start,2),flush=True)
    return data


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--group",choices=["core","extra"],default="core")
    args=ap.parse_args()
    evaluate(args.group,CORE if args.group=="core" else EXTRA)
