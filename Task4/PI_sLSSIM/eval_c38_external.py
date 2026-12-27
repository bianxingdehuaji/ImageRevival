"""Predeclared external frozen inference. Only per-field metrics, no prediction files."""
from review_c34_widths import c,torch,np,tifffile,Path,digest,archive,get_model,ARCH,META,GROUPS,feature
from eval_c34_biotisr import predict,cosine
from review_c34_frozen import spectrum,corr
from eval_c33_optics import optical,db,source
from Task4.prepare_c38_external import ROOT,CELLS,SOURCES,PROJECT_ROOT
import hashlib,json,subprocess,sys,time,argparse
from scipy.ndimage import gaussian_filter

OUT = ARCH.parent/"c38/external"
NAMES = [f"{k}_Cell_{i:03d}_level_02.tif" for k in SOURCES for i in CELLS]
RIDS = [i for j in (1,3,4) for i in GROUPS[j]]
PROTOCOL = PROJECT_ROOT/"log/2026-12-26_Task4_C38_external_protocol.md"


def fingerprint(x):
    if x.ndim==3:
        x=x.mean(0)
    s=x.shape[0]//50
    y=x[:50*s,:50*s].reshape(50,s,50,s).mean((1,3)).astype(float)
    y-=gaussian_filter(y,3.)
    return (y/np.linalg.norm(y)).ravel()


def audit():
    result = {}
    for sub in ("raw","gt"):
        prior,keys,vs = set(),[],[]
        for split in ("train","val"):
            for p in sorted((c.BIOSR4_ROOT/split/sub).glob("*.tif")):
                x=tifffile.imread(p)
                prior.add(hashlib.sha256(x.tobytes()).hexdigest())
                keys.append([split,p.name])
                vs.append(fingerprint(x))
        assert len(vs)==616
        vs=np.stack(vs)
        seen = set()
        for name in NAMES:
            x=tifffile.imread(ROOT/sub/name)
            sha=hashlib.sha256(x.tobytes()).hexdigest()
            assert sha not in prior and sha not in seen
            seen.add(sha)
            s=vs @ fingerprint(x)
            assert s.max()<.98
            result.setdefault(name,{})[sub] = dict(sha=sha,nearest=keys[s.argmax()],corr=float(s.max()))
    return result


def run():
    deadline = time.monotonic()+2400
    while not all((ROOT/sub/n).is_file() for n in NAMES for sub in ("raw","gt")):
        if time.monotonic()>deadline:
            raise TimeoutError("Incomplete inputs")
        time.sleep(10)
    print("auditing inputs",flush=True)
    info = dict(manifest=audit(),protocol=digest(PROTOCOL),code=digest(Path(__file__)),
                weights={str(i):META["sha"][str(i)] for i in RIDS})
    path=OUT/"manifest.json"
    if path.exists():
        assert json.loads(path.read_text())==info
    else:
        archive(path,info)
    models={i:get_model(i) for i in RIDS}
    for name in NAMES:
        p=OUT/(name+".json")
        if p.exists():
            continue
        raw=tifffile.imread(ROOT/"raw"/name)
        g=tifffile.imread(ROOT/"gt"/name).astype("f")
        gt=c.norm_gt_01(g)
        ref=spectrum(gt)
        signed=spectrum(g)
        scores={}
        for j in (1,3,4):
            ft=feature(models[GROUPS[j][0]][0],raw)
            for i in GROUPS[j]:
                x=predict(models[i][1],ft)
                ps,ss=c.compute_psnr_ssim(x,gt)
                xf=spectrum(x)
                metrics=optical(x,gt,raw)
                scores[i]=dict(psnr=float(ps),ssim=float(ss),pearson=corr(x,gt),
                    nrmse=float(np.sqrt(np.mean((x-gt)**2))/max(np.ptp(gt),1e-8)),
                    hf=cosine(xf[0],ref[0]),hf_signed=cosine(xf[0],signed[0]),
                    upper_signed=cosine(xf[1],signed[1]),**metrics)
                assert abs(metrics['sr_frc']-cosine(xf[1],ref[1]))<.0001
        archive(p,dict(file=name,scores=scores))
        print(name,flush=True)


def register():
    rows=[json.loads((OUT/(n+".json")).read_text()) for n in NAMES]
    assert [r["file"] for r in rows]==NAMES and len(rows)==24
    info=json.loads((OUT/"manifest.json").read_text())
    assert info["protocol"]==digest(PROTOCOL) and info["code"]==digest(Path(__file__))
    for i in RIDS:
        tag=f"c38_ext_ccp_lyso_r{i}"
        _,p=source(i)
        assert digest(p)==info["weights"][str(i)][1]
        with db.get_sim_connection() as con:
            ids=con.execute("select run_id from sim_runs where model_name=?",(tag,)).fetchall()
            assert len(ids)<=1
        rid=ids[0][0] if ids else db.log_sim_run(model_name=tag,num_frames=9,scale=1,
            ckpt_path=p.relative_to(PROJECT_ROOT).as_posix(),task_tag="Task4_C38",
            loss_config=f"run_type=eval_only; source={i}; BioTISR 24; WF2_Hann_paired; t1 L02")
        with db.get_sim_connection() as con:
            seen={r[0] for r in con.execute("select sample_name from sim_metrics where run_id=?",(rid,))}
        for row in rows:
            n=row["file"]
            if n in seen:
                continue
            m=row["scores"][str(i)]
            db.log_sim_metric(run_id=rid,sample_name=n,eval_split="c38_"+n.split("_")[0],
                model_psnr=m["psnr"],model_ssim=m["ssim"],model_nrmse=m["nrmse"],
                squirrel_rse=m["rse"],model_fwhm_px=m["model_fwhm_px"],gt_fwhm_px=m["gt_fwhm_px"])
        with db.get_sim_connection() as con:
            logged=con.execute("select sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse,model_fwhm_px,gt_fwhm_px from sim_metrics where run_id=? order by sample_name",(rid,)).fetchall()
        assert [tuple(v) for v in logged]==[(r["file"],*[r["scores"][str(i)][k] for k in
            ("psnr","ssim","nrmse","rse","model_fwhm_px","gt_fwhm_px")]) for r in rows]
        subprocess.run([sys.executable,"-B","-X","utf8",str(PROJECT_ROOT/"db/sim_experiment_db.py"),"--audit"],check=True)
        index=OUT/"INDEX.md"
        line=f"- Run {rid} ← {i} · {tag} · 24 fields\n"
        if not index.exists() or line not in index.read_text(encoding="utf8"):
            with index.open("a",encoding="utf8") as f:
                f.write(line)


if __name__=="__main__":
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--register",action="store_true")
    if parser.parse_args().register:
        register()
    else:
        torch.cuda.set_per_process_memory_fraction(.2)
        run()
