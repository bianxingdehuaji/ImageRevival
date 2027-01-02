"""One matched Aniso retraining with the classical carrier estimator (C50)."""
import hashlib, json, time, subprocess, sys, shutil, traceback, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import tifffile
from c33_oe import PROJECT_ROOT,c,db,digest,save,source
from eval_c33_optics import DEVICE,optical,summary
from review_c34_frozen import archive,b,spectrum,cosine,predict
from audit_c44_bridge import AR,OUT,fields,load
from audit_c44_mechanism import private

ARCH=AR/"c50_classic_aniso"
PROTOCOL=PROJECT_ROOT/"log/2026-12-27_Task4_C50_classic_aniso.md"
CACHE=ARCH.parents[1]/"_c50_classic_s42_cache"
ARM="aniso_diff_wiener"
SEED=int(sys.argv[1]) if __name__=="__main__" and len(sys.argv)>1 else 42
SLOT=[42,123,2026].index(SEED)
BASE=[173,195,197][SLOT]
SHARED=ARCH
if SLOT:
    ARCH=SHARED/f"s{SEED}"
TAG=f"c50_aniso_classic_s{SEED}"
RUNNER=Path(__file__).resolve()
ARCH.mkdir(exist_ok=True)


def status(state,**kw):
    save(ARCH/"status.json",dict(state=state,updated=time.strftime("%F %T") if os.name!="nt" else time.strftime("%Y-%m-%d %H:%M:%S"),**kw))
    print(state,kw,flush=True)


def classic(raw):
    # Capture the very same refinement as C36, without completing a redundant reconstruction.
    ks=[]
    class Ready(Exception):
        pass
    def capture(*args,**kwargs):
        r=b._blind_estimate_direction(*args,**kwargs)
        ks.append(r[0])
        if len(ks)==3:
            raise Ready()
        return r
    try:
        private(b.sim_demod_generic,_blind_estimate_direction=capture)(raw)
    except Ready:
        pass
    k=np.asarray(ks)
    assert k.shape==(3,2) and np.isfinite(k).all()
    return k


def feature(raw,k):
    return c.compute_arm_raw_feature(ARM,raw,known_k=k)


def build(p):
    dest=CACHE/(p.stem+".npy")
    rec=SHARED/"cache"/(p.stem+".json")
    if SLOT:
        meta=load(rec)
        assert meta["raw"]==digest(p) and meta["sha"]==digest(dest)
        return
    if rec.exists() and dest.exists():
        assert load(rec)["sha"]==digest(dest)
        return
    raw=tifffile.imread(p)
    k=classic(raw)
    v=feature(raw,k).astype(np.float16)
    assert v.shape==(9,raw.shape[-1]*2,raw.shape[-1]*2) and np.isfinite(v).all()
    with dest.with_suffix(".partial").open("wb") as f:
        np.save(f,v)
    dest.with_suffix(".partial").replace(dest)
    save(rec,dict(file=p.name,sha=digest(dest),raw=digest(p),k=k.tolist()))


def prepare():
    raws=sorted((c.BIOSR4_ROOT/"train/raw").glob("*.tif"))
    vals=sorted((c.BIOSR4_ROOT/"val/raw").glob("*.tif"))
    assert len(raws)==582 and len(vals)==34
    cells=lambda paths:{p.name.split("_level")[0] for p in paths}
    assert not cells(raws)&cells(vals)
    assert all((p.parent.parent/"gt"/p.name).is_file() for p in raws+vals)
    for i in (BASE,138):
        assert digest(source(i)[1])==load(OUT/"manifest.json")["models"][str(i)]["sha"]
    check=next(p for p in vals if p.name.startswith("Micro"))
    assert np.allclose(classic(tifffile.imread(check)),load(AR/"c36/reverse"/(check.name+".json"))["classic_k"],atol=1e-10)
    CACHE.mkdir(exist_ok=True)
    (SHARED/"cache").mkdir(exist_ok=True)
    assert shutil.disk_usage(CACHE).free>18*1024**3
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j,_ in enumerate(pool.map(build,raws),1):
            if j==1 or j%5==0 or j==582:
                status("features",done=j,total=582)
    return raws,vals


def write_weight(tag,info):
    p=c.CKPT_DIR/(tag+time.strftime("_%Y%m%d_%H%M%S.pth"))
    tmp=p.with_suffix(".partial")
    with tmp.open("xb") as f:
        torch.save(info,f)
    tmp.rename(p)
    return p


def train(raws):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    ds=c.C32Dataset(ARM,raws,c.BIOSR4_ROOT/"train/gt",CACHE,seed=SEED)
    loader=c.DataLoader(ds,batch_size=8,shuffle=False,num_workers=0,pin_memory=True)
    net=c.build_model(ARM).to(DEVICE)
    init=c.state_dict_sha256(net.state_dict())
    opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60,eta_min=1e-6)
    losses,hashes=[],[]
    best=float("inf")
    snapshots=sorted(c.CKPT_DIR.glob(TAG+"_resume_*.pth"),key=lambda p:p.stat().st_mtime)
    if snapshots:
        r=torch.load(snapshots[-1],map_location="cpu",weights_only=True)
        assert r["protocol"]==digest(PROTOCOL) and r["runner"]==digest(RUNNER)
        net.load_state_dict(r["net"])
        opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["scheduler"])
        losses,hashes,best,best_state=r["losses"],r["hashes"],r["best"],r["best_state"]
        torch.set_rng_state(r["rng"])
        torch.cuda.set_rng_state(r["cuda"])
    for ep in range(len(losses),60):
        ds.epoch=ep
        batches=hashlib.sha256()
        total=0.
        net.train()
        for x,y in loader:
            batches.update(y.numpy().tobytes())
            batches.update(x[:,:3].numpy().tobytes())
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=torch.nn.functional.l1_loss(net(x.to(DEVICE)),y.to(DEVICE))
            if not torch.isfinite(loss):
                raise FloatingPointError(TAG)
            loss.backward()
            opt.step()
            total+=loss.item()
        sched.step()
        losses.append(total/len(loader))
        hashes.append(batches.hexdigest())
        if losses[-1]<best:
            best=losses[-1]
            best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if (ep+1)%5==0:
            write_weight(TAG+"_resume",dict(net=net.state_dict(),opt=opt.state_dict(),scheduler=sched.state_dict(),
                best=best,best_state=best_state,losses=losses,hashes=hashes,protocol=digest(PROTOCOL),
                runner=digest(RUNNER),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))
        status("training",epoch=ep+1,loss=losses[-1],best=best)
    return write_weight(TAG+"_best",dict(arm=ARM,carrier="classic",seed=SEED,epochs=60,lr=1e-4,
        scale=1,num_frames=9,initial_sha256=init,epoch_dc_gt_sha256=hashes,losses=losses,best_loss=best,
        model_state_dict=best_state,runner=digest(RUNNER),protocol=digest(PROTOCOL)))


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
    cfg = f"run_type=train; L1; Aniso classic k; seed={SEED}" if train else f"run_type=eval_only; source={source_id}"
    rid = db.log_sim_run(model_name=tag, task_tag="Task4_C50", scale=1, num_frames=9,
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



@torch.inference_mode()
def evaluate(path,vals):
    state=torch.load(path,map_location="cpu",weights_only=True)
    net=c.build_model(ARM)
    net.load_state_dict(state.pop("model_state_dict"))
    net.eval().to(DEVICE)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    rows=[]
    for p in vals:
        dest=ARCH/"validation"/(p.name+".json")
        if not dest.exists():
            raw=tifffile.imread(p)
            gt=c.norm_gt_01(tifffile.imread(p.parent.parent/"gt"/p.name))
            pred=predict(net,feature(raw,classic(raw)))
            ps,ss=c.compute_psnr_ssim(pred,gt)
            err=float(np.sqrt(np.mean((pred-gt)**2))/max(float(np.ptp(gt)),1e-8))
            save(dest,dict(file=p.name,psnr=float(ps),ssim=float(ss),nrmse=err,**optical(pred,gt,raw)))
        rows.append(load(dest))
        status("validation",done=len(rows))
    data=[]
    for split,folder,name,p in fields():
        if split!="C20":
            continue
        dest=ARCH/"external"/p.name
        if not dest.exists():
            raw=tifffile.imread(folder/"raw"/name)
            ref=spectrum(c.norm_gt_01(tifffile.imread(folder/"gt"/name)))
            old=load(AR/"c36/reverse"/p.name)
            res={}
            for key,k,baseline in [("classic",old["classic_k"],old["aniso"][SLOT]),
                                    ("hifi",load(p)["k"],load(p)["aniso"][SLOT])]:
                pred=predict(net,feature(raw,np.asarray(k)))
                res[key]=[baseline,[float(cosine(u,v)) for u,v in zip(spectrum(pred),ref)]]
            save(dest,dict(file=name,**res))
        data.append(load(dest))
        status("transfer",done=len(data))
    assert len(data)==44
    mat=np.array([[r[k] for k in ("classic","hifi")] for r in data])
    inter=np.diff(np.diff(mat,axis=1),axis=2)[:,0,0,:]
    boot=inter[np.random.default_rng(42).integers(0,44,(10000,44))].mean(1)
    return dict(state,biosr4_val_rows=rows,biosr4_val_summary=summary(rows),
                external_means=mat.mean(0).tolist(),paired_interaction=inter.mean(0).tolist(),
                ci95=np.quantile(boot,[.025,.975],axis=0).tolist())


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    assert torch.cuda.is_bf16_supported()
    status("preflight")
    if (ARCH/(TAG+".json")).exists():
        status("complete",run_id=load(ARCH/(TAG+".json"))["run_id"])
        return
    raws,vals=prepare()
    snapshots=sorted(c.CKPT_DIR.glob(TAG+"_best_*.pth"),key=lambda p:p.stat().st_mtime)
    path=snapshots[-1] if snapshots else train(raws)
    result=evaluate(path,vals)
    save(ARCH/"pending.json",dict(result,ckpt_path=path.relative_to(PROJECT_ROOT).as_posix()))
    while not (AR/"c46_49_pilot/summary.json").exists():
        status("awaiting_pilot_archive")
        time.sleep(120)
    rid=record(TAG,path,result)
    if SLOT:
        status("complete",run_id=rid,baseline=BASE,interaction=result["paired_interaction"])
        return
    with (PROJECT_ROOT/"log/2026-12-27_Task4_C50_result.md").open("x",encoding="utf8") as f:
        f.write(f"# C50 单种子结果 · Run {rid}\n\n[协议](2026-12-27_Task4_C50_classic_aniso.md) · [记录](../output/Task4/PI_sLSSIM/archive_records/c50_classic_aniso/{TAG}.json)\n\n")
        f.write("BioSR 34 场均值 "+str(result["biosr4_val_summary"])+"\n\n")
        f.write("C20 44 场。新模型减 Run 173 的 HiFi−经典变化，HF15/HF22 "+str(result["paired_interaction"])+"，95% 区间 "+str(result["ci95"])+"。单种子事后诊断。\n")
    with (PROJECT_ROOT/"log/README.md").open("a",encoding="utf8") as f:
        f.write(f"\n- [C50 单种子结果 Run {rid}](2026-12-27_Task4_C50_result.md)\n")
    status("complete",run_id=rid,summary=result["biosr4_val_summary"],interaction=result["paired_interaction"])


if __name__=="__main__":
    try:
        main()
    except Exception:
        status("failed",detail=traceback.format_exc())
        raise
