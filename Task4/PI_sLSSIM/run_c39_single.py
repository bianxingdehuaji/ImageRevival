"""C39: matched single-Wiener controls, using the C33 crop sequence."""
import hashlib, json, time, subprocess, sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
import tifffile
from c33_oe import ARCH as A33, PROJECT_ROOT, c, db, digest, save
from eval_c33_optics import DEVICE, optical, summary
from report_c33_pairs import get
from review_c34_frozen import archive
from report_c34_review import paired

ARCH=A33.parent/"c39"
CACHE=A33.parents[1]/"_c39_oe_cache"
PROTOCOL=PROJECT_ROOT/"log/2026-12-26_Task4_C39_single_protocol.md"
MW="mw_no_hf_retrain"
S50="single_w050_retrain"
S05="single_w005_retrain"
S18="single_w018_retrain"
ARMS=(MW,S50,S05,S18)
SEEDS=(42,123,2026)
SPLITS={"val":c.BIOSR4_ROOT/"val",**{k:c.STRESS_ROOT/k for k in ("snr_low","snr_very_low")}}


def status(stage, **kw):
    save(ARCH/(stage+"_status.json"),dict(updated=time.strftime("%Y-%m-%d %H:%M:%S"),**kw))
    print(kw,flush=True)


def adapt(arm,x):
    out=x.copy()
    if arm!=MW:
        idx={S05:3,S18:4,S50:5}[arm]
        out[3:6]=x[idx]
    out[6:9]=0
    return out


@lru_cache(maxsize=48)
def target(path):
    return c.norm_gt_01(tifffile.imread(path))


class Crops(c.C32Dataset):
    def __getitem__(self,idx):
        rng=np.random.default_rng(self.seed*1000003+self.epoch*10007+idx)
        p=self.raw_files[int(rng.integers(len(self.raw_files)))]
        f=np.load(self.cache_dir/(p.stem+".npy"),mmap_mode="r")
        _,h,w=f.shape
        y,x=int(rng.integers(h-127)),int(rng.integers(w-127))
        fp=adapt(self.arm,f[:,y:y+128,x:x+128].astype("f"))
        gp=target(self.gt_dir/p.name)[y:y+128,x:x+128]
        for axis in (-1,-2):
            if rng.random()<.5:
                fp,gp=np.flip(fp,axis),np.flip(gp,axis)
        return torch.from_numpy(np.concatenate([fp,self.psf]).astype("f")),torch.from_numpy(gp[None].copy().astype("f"))


def check():
    raws=sorted((c.BIOSR4_ROOT/"train/raw").glob("*.tif"))
    assert len(raws)==582
    for seed in SEEDS:
        args=(S50,raws,c.BIOSR4_ROOT/"train/gt",CACHE/"multi_wiener",seed)
        a,b=c.C32Dataset(*args),Crops(*args)
        for ep,idx in [(0,0),(7,41),(59,511)]:
            a.epoch=b.epoch=ep
            assert all(torch.equal(x,y) for x,y in zip(a[idx],b[idx]))
    def ids(folder):
        return {p.name:hashlib.sha256(tifffile.imread(p).tobytes()).hexdigest() for p in sorted((folder/"gt").glob("*.tif"))}
    train_gt=ids(c.BIOSR4_ROOT/"train")
    split={k:ids(v) for k,v in SPLITS.items()}
    assert not set(train_gt.values()).intersection(split["val"].values())
    for k in list(SPLITS)[1:]:
        assert len(set(split[k].values()))==16 and set(split[k].values())<=set(split["val"].values())
    result=dict(unique_train=len(set(train_gt.values())),splits=split,matched_crops=9)
    p=ARCH/"split_check.json"
    if p.exists():
        assert json.loads(p.read_text())==result
    else:
        archive(p,result)
    return raws


def train(arm, seed, tag, raws):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = Crops(arm,raws,c.BIOSR4_ROOT/"train/gt",CACHE/"multi_wiener",seed=seed)
    loader = c.DataLoader(ds,batch_size=8,shuffle=False,num_workers=0,pin_memory=True)
    model = c.build_model(MW).to(DEVICE)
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
    rid = db.log_sim_run(model_name=tag, task_tag="Task4_C39_OE", scale=1, num_frames=9,
                         epochs=60 if train else 0, lr=1e-4 if train else 0.,
                         best_loss=result.get("best_loss"), ckpt_path=rel,
                         loss_config=cfg+"; optics=WF2_Hann_paired; "+tag)
    for r in rows:
        db.log_sim_metric(run_id=rid,sample_name=r["file"],eval_split="biosr4_val",
                          model_psnr=r["psnr"],model_ssim=r["ssim"],model_nrmse=r["nrmse"],
                          squirrel_rse=r["rse"],model_fwhm_px=r["model_fwhm_px"],gt_fwhm_px=r["gt_fwhm_px"])
    archive(ARCH / (tag+".json"),dict(payload,run_id=rid))
    with (ARCH / "INDEX.md").open("a",encoding="utf8") as file:
        file.write(f"\n- Run {rid} [{tag}]({tag}.json) · {cfg}\n")
    subprocess.run([sys.executable,"-B","-X","utf8",str(PROJECT_ROOT / "db/sim_experiment_db.py"),"--audit"],
                   check=True)
    return rid


def replay(paths):
    models={}
    for key,path in paths.items():
        state=torch.load(path,map_location="cpu",weights_only=True)
        model=c.build_model(MW)
        model.load_state_dict(state["model_state_dict"])
        assert all(torch.isfinite(p).all() for p in model.parameters())
        models[key]=model.eval().to(DEVICE)
    cfg={k:digest(v) for k,v in paths.items()}
    data={}
    for split,folder in SPLITS.items():
        data[split]=[]
        for p in sorted((folder/"raw").glob("*.tif")):
            dest=ARCH/"fields"/split/(p.name+".json")
            if not dest.exists():
                raw=tifffile.imread(p)
                gt=c.norm_gt_01(tifffile.imread(folder/"gt"/p.name))
                ft=c.compute_arm_raw_feature("multi_wiener",raw)
                scores={}
                for k,m in models.items():
                    pred=c.tiled_infer(m,adapt(k.rsplit("_s",1)[0],ft),DEVICE)
                    psnr,ssim=c.compute_psnr_ssim(pred,gt)
                    scores[k]=dict(file=p.name,psnr=float(psnr),ssim=float(ssim),
                        nrmse=float(np.sqrt(np.mean((pred-gt)**2))/max(np.ptp(gt),1e-8)),**optical(pred,gt,raw))
                archive(dest,dict(models=cfg,scores=scores))
            d=json.loads(dest.read_text())
            assert d["models"]==cfg
            data[split].append(d["scores"])
            status("evaluation",split=split,n=len(data[split]))
        assert len(data[split])==(34 if split=="val" else 16)
    return data


def report(data,runs):
    results={"runs":runs}
    for split,rows in data.items():
        out={}
        for metric in ["psnr","ssim","sr_frc"]:
            def matrix(arm):
                return np.array([[r[f"{arm}_s{s}"][metric] for s in SEEDS] for r in rows])
            group={k:matrix(k) for k in ARMS}
            effects={}
            for arm in ARMS[1:]:
                delta=group[MW]-group[arm]
                boot=np.random.default_rng(42).choice(delta.mean(1),(10000,len(rows))).mean(1)
                effects[arm]=dict(**paired(delta),additional=paired(delta[:,1:]),
                    simultaneous_ci=np.quantile(boot,[.025/3,1-.025/3]).tolist())
            out[metric]=dict(means={k:float(v.mean()) for k,v in group.items()},effects=effects)
        results[split]=out
    results["passed"]=all(v["simultaneous_ci"][0]>0 for v in results["snr_very_low"]["psnr"]["effects"].values())
    archive(ARCH/"summary.json",results)


def main():
    torch.set_num_threads(1)
    raws=check()
    if "--check" in sys.argv:
        return
    assert (A33/"completion_review.json").exists()
    paths,runs={},{}
    for seed in SEEDS:
        for arm in ARMS:
            key=f"{arm}_s{seed}"
            tag="c39_"+key
            if arm in (MW,S50):
                rec=get(arm,seed)
                paths[key]=PROJECT_ROOT/rec["ckpt_path"]
                runs[key]=rec["run_id"]
                continue
            prev=list(c.CKPT_DIR.glob(tag+"_*.pth"))
            assert len(prev)<=1
            path=prev[0] if prev else train(arm,seed,tag,raws)
            meta=torch.load(path,map_location="cpu",weights_only=True)
            assert meta["arm"]==arm and meta["seed"]==seed and meta["protocol"]==digest(PROTOCOL)
            if seed!=42:
                ref=get(MW,seed)
                for k in ("initial_sha256","dc_gt_sha256"):
                    assert meta[k]==ref[k],k
            paths[key]=path
    status("training",state="evaluating")
    data=replay(paths)
    for key,path in paths.items():
        if key in runs:
            continue
        tag="c39_"+key
        dest=ARCH/(tag+".json")
        if dest.exists():
            runs[key]=json.loads(dest.read_text())["run_id"]
            continue
        meta=torch.load(path,map_location="cpu",weights_only=True)
        del meta["model_state_dict"]
        rows=[r[key] for r in data["val"]]
        runs[key]=record(tag,path,dict(meta,biosr4_val_rows=rows,biosr4_val_summary=summary(rows),
                   val_stress_rows={s:[r[key] for r in data[s]] for s in list(SPLITS)[1:]}))
    report(data,runs)
    status("training",state="complete")


if __name__=="__main__":
    main()
