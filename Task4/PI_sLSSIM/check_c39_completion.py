"""Independent readback of C39 metrics, sample pairing, provenance and robustness."""
import sqlite3
from run_c39_single import ARCH,PROJECT_ROOT,digest,SEEDS,ARMS,SPLITS,MW,get,np,torch,c,archive,json,PROTOCOL
from report_c33_pairs import rows


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def main():
    torch.set_num_threads(1)
    summary=load(ARCH/"summary.json")
    con=sqlite3.connect((PROJECT_ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    data={s:{p.name[:-5]:load(p) for p in (ARCH/"fields"/s).glob("*.tif.json")} for s in SPLITS}
    results={}
    for key,rid in summary["runs"].items():
        arm,seed=key.rsplit("_s",1)
        seed=int(seed)
        old=arm in ARMS[:2]
        rec=get(arm,seed) if old else load(ARCH/("c39_"+key+".json"))
        assert rec["run_id"]==rid
        rel,loss,epochs=con.execute("SELECT ckpt_path,best_loss,epochs FROM sim_runs WHERE run_id=?",(rid,)).fetchone()
        assert rel==rec["ckpt_path"] and epochs==60
        path=PROJECT_ROOT/rel
        sha=digest(path)
        ck=torch.load(path,map_location="cpu",weights_only=True)
        assert ck["arm"]==arm and ck["seed"]==seed
        model=c.build_model(MW)
        model.load_state_dict(ck["model_state_dict"])
        assert all(torch.isfinite(v).all() for v in model.parameters())
        if not old:
            assert rec["sha256"]==sha and digest(PROTOCOL)==rec["protocol"]
            assert rec["best_loss"]==loss==min(ck["losses"]) and len(ck["losses"])==60
            sql=con.execute("SELECT sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse,model_fwhm_px,gt_fwhm_px FROM sim_metrics WHERE run_id=? ORDER BY sample_name",(rid,)).fetchall()
            assert sql==sorted(tuple(r[k] for k in ["file","psnr","ssim","nrmse","rse","model_fwhm_px","gt_fwhm_px"]) for r in rows(rec,"val"))
            assert len(sql)==34
        errors={}
        for s,fields in data.items():
            assert len(fields)==(34 if s=="val" else 16)
            orig={r["file"]:r for r in rows(rec,s)}
            assert set(fields)==set(orig)
            assert all(f["models"][key]==sha for f in fields.values())
            errors[s]={m:max(abs(orig[n][m]-f["scores"][key][m]) for n,f in fields.items()) for m in ("psnr","ssim")}
        results[key]=dict(id=rid,sha=sha,max_diff=errors)
    con.close()
    for s,fields in data.items():
        out={}
        for arm in ARMS[1:]:
            deltas={}
            for n,f in sorted(fields.items()):
                def scores(a):
                    return np.array([f["scores"][f"{a}_s{seed}"]["psnr"] for seed in SEEDS])
                deltas[n]=scores(MW)-scores(arm)
            mean=np.array(list(deltas.values())).mean()
            assert abs(mean-summary[s]["psnr"]["effects"][arm]["delta"])<1e-9
            out[arm]={st:float(np.mean([v for n,v in deltas.items() if n.split("_")[0]==st]))
                      for st in sorted({n.split("_")[0] for n in deltas})}
        results[s]=out
    dest=ARCH/"verified.json"
    if dest.exists():
        assert load(dest)==results
    else:
        archive(dest,results)


if __name__=="__main__":
    main()
