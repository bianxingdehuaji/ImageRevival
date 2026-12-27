"""Read-only audit of all C33 trained checkpoints and matched comparisons."""
import sqlite3
import numpy as np
import json
from pathlib import Path
from report_c33_pairs import get, contrast
from c33_oe import ARCH,PROJECT_ROOT,digest,c
from review_c34_frozen import archive
from report_c34_review import paired
import torch

SEEDS=(42,123,2026)
ARMS=("mw_static_ca","multi_wiener","mw_no_hf_retrain","single_w050_retrain")


def audit():
    torch.set_num_threads(1)
    db=sqlite3.connect((PROJECT_ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    manifest=json.loads((ARCH.parent/"c34_review/external.json").read_text())["manifest"]
    names=sorted(x["file"] for x in manifest if x["c20"])
    assert len(names)==44
    results={}
    reviewed={}
    for seed in SEEDS:
        hashes=set()
        for arm in ARMS:
            rec=get(arm,seed)
            reviewed[arm,seed]=rec
            rid=rec["run_id"]
            rel,loss=db.execute("SELECT ckpt_path,best_loss FROM sim_runs WHERE run_id=?",(rid,)).fetchone()
            assert rel==rec["ckpt_path"]
            # Legacy C32 serializes loss to six decimals, C33 retains full precision.
            assert (loss if "sha256" in rec else round(loss,6))==rec["best_loss"]
            path=PROJECT_ROOT/rel
            sha=digest(path)
            if "sha256" in rec:
                assert sha==rec["sha256"]
                hashes.add(rec["dc_gt_sha256"])
            ck=torch.load(path,map_location="cpu",weights_only=True)
            assert ck["arm"]==arm and ck["seed"]==seed
            model=c.build_model(arm)
            model.load_state_dict(ck["model_state_dict"],strict=True)
            assert all(torch.isfinite(p).all() for p in model.parameters())
            rows=db.execute("SELECT sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics WHERE run_id=? ORDER BY sample_name",(rid,)).fetchall()
            assert len(rows)==34
            recorded=sorted((x["file"],x["psnr"],x["ssim"],x["nrmse"],x["rse"]) for x in rec["biosr4_val_rows"])
            assert rows==recorded
            results[str(rid)]=dict(arm=arm,seed=seed,sha=sha,verified_batches="dc_gt_sha256" in rec)
        assert len(hashes)==1
    db.close()
    for key,left,right in [("static_dynamic",ARMS[0],ARMS[1]),("nohf_dynamic",ARMS[2],ARMS[1]),
                           ("multi_single",ARMS[2],ARMS[3])]:
        results[key]={}
        for group,seeds in [("all",SEEDS),("matched_new",SEEDS[1:])]:
            raw=contrast(left,right,list(seeds))
            result={k:v for k,v in raw.items() if not k.startswith("external")}
            for m in ("psnr","ssim"):
                def ext(arm,seed):
                    rows={v["file"]:v[m] for v in reviewed[arm,seed]["biotisr_rows"]}
                    assert len(rows)==54
                    return np.array([rows[name] for name in names])
                result["corrected_c20_"+m]=paired(np.stack([ext(left,s)-ext(right,s) for s in seeds],axis=1))
            results[key][group]=result
    path=ARCH/"completion_review.json"
    if path.exists():
        assert json.loads(path.read_text())==results
    else:
        archive(path,results)


if __name__=="__main__":
    audit()
