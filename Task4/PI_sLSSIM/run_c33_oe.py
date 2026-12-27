"""Sequential matched C32 retraining using the separate, validated C33 cache."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
import tifffile
from c33_oe import ARCH, CACHE, PROTOCOL, c, digest, save, status
from eval_c33_optics import DEVICE, optical, record, summary

JOBS = [(arm,s) for s in (123,2026) for arm in ("mw_no_hf_retrain","single_w050_retrain")]
JOBS += [("multi_wiener",42)]
JOBS += [(arm,s) for s in (123,2026) for arm in ("multi_wiener","mw_static_ca")]


def train(arm, seed, tag, raws):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = c.C32Dataset(arm,raws,c.BIOSR4_ROOT/"train/gt",CACHE/"multi_wiener",seed=seed)
    loader = c.DataLoader(ds,batch_size=8,shuffle=False,num_workers=0,pin_memory=True)
    model = c.build_model(arm).to(DEVICE)
    init = c.state_dict_sha256(model.state_dict())
    opt = torch.optim.Adam(model.parameters(),lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60,eta_min=1e-6)
    loss_fn = torch.nn.L1Loss()
    losses, batches = [], hashlib.sha256()
    best = float("inf")
    for ep in range(60):
        ds.epoch = ep
        model.train()
        total = 0.
        for x,y in loader:
            # Common target and DC channels must match across all arms within a seed.
            batches.update(y.numpy().tobytes())
            batches.update(x[:,:3].numpy().tobytes())
            x,y = x.to(DEVICE,non_blocking=True),y.to(DEVICE,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(x),y)
            loss.backward()
            opt.step()
            total += loss.item()
        scheduler.step()
        losses.append(total/len(loader))
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(tag)
        if losses[-1] < best:
            best = losses[-1]
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        status("training",state="training",tag=tag,epoch=ep+1,loss=losses[-1],best=best)
    meta = dict(arm=arm,seed=seed,epochs=60,scale=1,lr=1e-4,num_frames=9,
                n_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                initial_sha256=init,dc_gt_sha256=batches.hexdigest(),best_loss=best,losses=losses,
                protocol=digest(PROTOCOL),runner_sha256=digest(Path(__file__)))
    path = c.CKPT_DIR / (tag+time.strftime("_%Y%m%d_%H%M%S.pth"))
    with path.open("xb") as f:
        torch.save(dict(meta,model_state_dict=best_state),f)
    return path


def evaluate(path, tag):
    ckpt = torch.load(path,map_location="cpu",weights_only=True)
    arm = ckpt["arm"]
    model = c.build_model(arm)
    model.load_state_dict(ckpt.pop("model_state_dict"))
    model.eval().to(DEVICE)
    status("training",state="validation",tag=tag)
    ev = c.full_eval_suite(arm,model,DEVICE)
    # Keep the C32 legacy optics only under distinct names. Re-score the same
    # weights with the weekly report's widefield reference and Hann window.
    folder = c.BIOSR4_ROOT/"val"
    rows = ev["biosr4_val_rows"]
    for r in rows:
        raw = tifffile.imread(folder/"raw"/r["file"])
        gt = c.norm_gt_01(tifffile.imread(folder/"gt"/r["file"]))
        feat = c.adapt_feature_for_arm(arm,c.compute_arm_raw_feature("multi_wiener",raw))
        pred = c.tiled_infer(model,feat,DEVICE)
        r["legacy_gt_rmse"] = r.pop("rse")
        r["legacy_unwindowed_band"] = r.pop("sr_frc")
        r.update(optical(pred,gt,raw))
    ev["biosr4_val_summary"]["all_34"].update(summary(rows))
    rid = record(tag,path,dict(ckpt,**ev))
    status("training",state="recorded",run_id=rid,tag=tag)


def main():
    raws = sorted((c.BIOSR4_ROOT/"train/raw").glob("*.tif"))
    assert len(raws)==582
    while True:
        ready = ARCH/"cache_status.json"
        count = len(list((CACHE/"multi_wiener").glob("*.npy")))
        if ready.exists() and json.loads(ready.read_text())["state"]=="ready" and count==582:
            break
        status("training",state="waiting for cache",cached=count,jobs=JOBS)
        time.sleep(30)
    for arm,seed in JOBS:
        tag = f"c33_{arm}_s{seed}"
        if (ARCH/(tag+".json")).exists():
            continue
        paths = sorted(c.CKPT_DIR.glob(tag+"_*.pth"), key=lambda p:p.stat().st_mtime)
        path = paths[-1] if paths else train(arm,seed,tag,raws)
        evaluate(path,tag)
        from report_c33_pairs import report
        try:
            report()
        except Exception as error:
            status("statistics",state="review required",detail=repr(error))
    # Remove only the 582 disposable arrays created for this queue.
    root = (CACHE/"multi_wiener").resolve()
    if root != CACHE.resolve()/"multi_wiener" or CACHE.is_symlink():
        raise RuntimeError("Unexpected cache location")
    for p in raws:
        file = root/(p.stem+".npy")
        if file.resolve().parent == root:
            file.unlink()
    status("training",state="complete",jobs=len(JOBS))


if __name__=="__main__":
    main()
