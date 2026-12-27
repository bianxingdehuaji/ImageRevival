"""Frozen, per-source diagnostics. Does not edit C33 records or open a writable DB."""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import tifffile
from eval_c33_optics import c,b,w,optical,source,digest,DEVICE
from review_c34_frozen import archive

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCH = PROJECT_ROOT/"output/Task4/PI_sLSSIM/archive_records/c34_evidence"
META = json.loads((ARCH.parent/"c34_review/external.json").read_text())
GROUPS = META["runs"]


def get_model(rid):
    name,path = source(rid)
    assert [name,digest(path)] == META["sha"][str(rid)]
    ck = torch.load(path,map_location="cpu",weights_only=True)
    arm = ck["arm"]
    m = (b if rid<160 else c).build_model(arm)
    m.load_state_dict(ck["model_state_dict"],strict=True)
    return arm,m.to(DEVICE).eval()


def feature(arm, raw):
    if arm in ("multi_wiener","aniso_diff_wiener"):
        return c.compute_arm_raw_feature(arm,raw)
    ft = b.compute_arm_hr_feature(arm,raw)
    return np.repeat(ft,9,axis=0) if len(ft)==1 else ft


def widths(x,lines):
    values = []
    for l in lines:
        v = w.compute_fwhm_from_profile(w.sample_profile_1d(x,l["ys"],l["xs"]),step_px=.25)
        values.append(float(v) if v is not None and 1<v<15 else None)
    return values


def biosr():
    folder = c.BIOSR4_ROOT/"val"
    models = {i:get_model(i) for group in GROUPS[3:] for i in group}
    paths = sorted((folder/"raw").glob("*.tif"))
    assert len(paths)==34
    for p in paths:
        dst = ARCH/"biosr"/(p.stem+".json")
        if dst.exists():
            assert json.loads(dst.read_text())["code"]==digest(Path(__file__))
            continue
        raw = tifffile.imread(p)
        gt = c.norm_gt_01(tifffile.imread(folder/"gt"/p.name))
        lines = list(w.find_representative_filament_profiles(gt,num_profiles=6))
        rec = dict(file=p.name,gt=widths(gt,lines),runs={},code=digest(Path(__file__)),
                   raw_sha=digest(p),gt_sha=digest(folder/"gt"/p.name))
        for group in GROUPS[3:]:
            ft = feature(models[group[0]][0],raw)
            for i in group:
                pred = c.tiled_infer(models[i][1],ft,DEVICE)
                ps,ss = c.compute_psnr_ssim(pred,gt)
                rec["runs"][str(i)] = dict(widths=widths(pred,lines),psnr=float(ps),ssim=float(ss),
                    sha=META["sha"][str(i)][1],**optical(pred,gt,raw))
        archive(dst,rec)
        print(p.name,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.2)
    with torch.inference_mode():
        biosr()
