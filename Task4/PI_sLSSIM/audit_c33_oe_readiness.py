"""Frozen sensitivity tests for the OE review. No updates to checkpoints or DB."""
import json
import re
from pathlib import Path
import numpy as np
import tifffile
import torch
from audit_c33_gratings import GROUPS, b, c, pair, w
from c33_oe import ARCH, digest, save, source
from Task4.prepare_biotisr import CELLS, HOLDOUT

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def check_external():
    files = sorted(p for p in (c.BIOTISR_ROOT / "gt").glob("*.tif") if "Cell_054" not in p.name)
    rows = []
    for idx, p in enumerate(files):
        cell = int(re.search(r"Cell_(\d+)", p.name)[1])
        gt = c.norm_gt_01(tifffile.imread(p)).astype(np.float64)
        psnr, ssim = c.compute_psnr_ssim(np.zeros_like(gt), gt)
        rows.append(dict(file=p.name, cell=cell, c19=cell in CELLS, c20=cell in HOLDOUT,
                         sorted44=idx>=10, psnr=psnr, ssim=ssim, mean=float(gt.mean())))
    assert len(rows)==54 and sum(r["c20"] for r in rows)==44
    for key in ("sorted44","c20"):
        print(key, np.mean([[r["psnr"],r["ssim"]] for r in rows if r[key]], axis=0))
    return rows


@torch.inference_mode()
def replay():
    archived = json.loads((ARCH/"grating_match1_blind1_rep0.json").read_text(encoding="utf8"))
    models = {}
    for arm, ids in GROUPS.items():
        for rid in ids:
            _, path = source(rid)
            assert digest(path)==archived["models"][str(rid)]["sha256"]
            m = b.build_model(arm)
            m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model_state_dict"])
            models[rid] = m.eval().cuda()
    rows = []
    otf = c.build_sim_otf(256)
    for i in range(24):
        (a,b0,mask), raws, seed, ratio = pair(i,otf,True,0)
        delta = (a-b0)[mask].astype(np.float64)
        for arm, ids in GROUPS.items():
            if arm in ("full9","dfcan_1x"):
                feats = [b.compute_arm_hr_feature(arm,x) for x in raws]
            else:
                feats = [w.build_stem_feat(x,arm=="eq_fullstem",True,None) for x in raws]
            for rid in ids:
                xa, xb = [w.infer_256(models[rid],f,torch.device("cuda")) for f in feats]
                hit, margin, tie = c.cross_pair_score(xa,xb,a,b0,mask)
                dp = xa[mask].astype(np.float64)-xb[mask].astype(np.float64)
                # Same normalized MSE difference as C24, without fitting either output.
                raw = float(np.mean(dp*delta)/np.mean(delta**2))
                cos = float(np.mean(dp*delta)/max(np.sqrt(np.mean(dp**2)*np.mean(delta**2)),1e-12))
                rows.append(dict(pair=i, seed=seed, run_id=rid, ratio=ratio, fitted_hit=hit,
                                 fitted_margin=margin, fitted_tie=tie, raw_margin=raw,
                                 raw_hit=int(raw>0), raw_tie=int(raw==0), cosine=cos))
        print("pairs",i+1,flush=True)
    for rid in models:
        rr = [r for r in rows if r["run_id"]==rid]
        print(rid,sum(r["fitted_hit"] for r in rr),sum(r["raw_hit"] for r in rr),
              np.mean([r["raw_margin"] for r in rr]),np.mean([r["cosine"] for r in rr]))
    return dict(models=archived["models"], rows=rows)


if __name__ == "__main__":
    out = ARCH/"oe_readiness_controls.json"
    if out.exists():
        raise FileExistsError(out)
    save(out,dict(black=check_external(),match1_blind1_rep0=replay()))
