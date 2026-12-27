"""C33 harmonized optical replay and append-only logging."""
import subprocess
import numpy as np
import torch
import tifffile
from c33_oe import ARCH, PROTOCOL, PROJECT_ROOT, c, db, digest, save, source, status
import json
import sys
from Task4.PI_sLSSIM import audit_weekly_report_suppl as w, run_c27_biosr4 as b

DEVICE = torch.device("cuda")
RUNS = (136,138,140,167,168,166,162,137,139,152,153,141,142,143,144,154,155,156,157,163,164)


def optical(pred, gt, raw):
    wf = c.align_raw_stack_to_size(c.norm_raw_01(raw), *gt.shape).mean(axis=0)
    rse, r2, _ = w.compute_squirrel_rse_and_r2(pred, wf, psf_sigma_px=2.)
    pairs = []
    for line in w.find_representative_filament_profiles(gt, num_profiles=6):
        widths = [w.compute_fwhm_from_profile(w.sample_profile_1d(img, line["ys"], line["xs"]),
                                               step_px=0.25) for img in (pred, gt)]
        if all(x is not None and 1 < x < 15 for x in widths):
            pairs.append(widths)
    pred_w, gt_w = map(float, np.median(pairs, axis=0)) if pairs else (None, None)
    return dict(rse=float(rse), rsp=float(np.sqrt(max(r2,0))),
                sr_frc=w.sr_band_frc(pred,gt), model_fwhm_px=pred_w, gt_fwhm_px=gt_w,
                paired_profiles=len(pairs))


def summary(rows):
    def avg(key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(values)) if values else None
    return {k:avg(k) for k in ("psnr","ssim","rse","rsp","sr_frc","model_fwhm_px","gt_fwhm_px")}


def record(tag, path, result, source_id=None):
    rows = result["biosr4_val_rows"]
    assert len(rows) == len({r["file"] for r in rows}) == 34
    train = source_id is None
    rel = path.relative_to(PROJECT_ROOT).as_posix()
    payload = dict(result, tag=tag, source_id=source_id, ckpt_path=rel, sha256=digest(path),
                   protocol=digest(PROTOCOL), optics="WF sigma2, Hann band, paired valid widths")
    json.dumps(payload, allow_nan=False)
    with db.get_sim_connection() as con:
        if con.execute("select 1 from sim_runs where model_name=?", (tag,)).fetchone():
            raise RuntimeError("Duplicate tag: " + tag)
    cfg = "run_type=train; L1" if train else f"run_type=eval_only; source={source_id}"
    rid = db.log_sim_run(model_name=tag, task_tag="Task4_C33_OE", scale=1, num_frames=9,
                         epochs=60 if train else 0, lr=1e-4 if train else 0.,
                         best_loss=result.get("best_loss"), ckpt_path=rel,
                         loss_config=cfg+"; optics=WF2_Hann_paired; "+tag)
    for r in rows:
        db.log_sim_metric(run_id=rid,sample_name=r["file"],eval_split="biosr4_val",
                          model_psnr=r["psnr"],model_ssim=r["ssim"],model_nrmse=r["nrmse"],
                          squirrel_rse=r["rse"],model_fwhm_px=r["model_fwhm_px"],gt_fwhm_px=r["gt_fwhm_px"])
    save(ARCH / (tag+".json"),dict(payload,run_id=rid))
    with (ARCH / "INDEX.md").open("a",encoding="utf8") as file:
        file.write(f"\n- Run {rid} [{tag}]({tag}.json) · {cfg}\n")
    subprocess.run([sys.executable,"-B","-X","utf8",str(PROJECT_ROOT / "db/sim_experiment_db.py"),"--audit"],
                   check=True)
    return rid


def replay(rid):
    tag = f"c33_optical_r{rid}"
    if (ARCH / (tag+".json")).exists():
        return
    name, path = source(rid)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    arm = ckpt["arm"]
    base = name.startswith("c27_")
    model = (b if base else c).build_model(arm)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(DEVICE)
    folder = c.BIOSR4_ROOT / "val"
    rows = []
    for p in sorted((folder / "raw").glob("*.tif")):
        raw = tifffile.imread(p)
        gt = c.norm_gt_01(tifffile.imread(folder/"gt"/p.name))
        if base:
            feat = b.compute_arm_hr_feature(arm,raw)
            if len(feat)==1:
                feat = np.repeat(feat,9,axis=0)
        else:
            feat = c.adapt_feature_for_arm(arm,c.compute_arm_raw_feature(c.get_cache_key(arm),raw))
        pred = (b if base else c).tiled_infer(model,feat,DEVICE)
        psnr,ssim = c.compute_psnr_ssim(pred,gt)
        rows.append(dict(file=p.name,struct=p.name.split("_")[0],psnr=float(psnr),ssim=float(ssim),
                         nrmse=float(np.sqrt(np.mean((pred-gt)**2))/max(np.ptp(gt),1e-8)), **optical(pred,gt,raw)))
        status("optics",state="evaluating",source=rid,fields=len(rows))
    result = dict(arm=arm,seed=ckpt["seed"],biosr4_val_rows=rows,biosr4_val_summary=summary(rows))
    record(tag,path,result,rid)


if __name__ == "__main__":
    for run in RUNS:
        replay(run)
    status("optics", state="complete")
