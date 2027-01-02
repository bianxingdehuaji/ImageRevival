"""Read-only inventory of run metadata, checkpoint tensors and split identities."""
from pathlib import Path
import sqlite3,hashlib,json,re,subprocess,collections
import numpy as np
import torch,tifffile

PROJECT_ROOT=Path(__file__).resolve().parents[2]
D=PROJECT_ROOT/"output/Task4/PI_sLSSIM/archive_records/plan_c_R221"
DATA=PROJECT_ROOT/"datasets/Task4"
DB=PROJECT_ROOT/"db/sim_experiments.db"


def save(name,obj):
    p=D/(name+".json")
    if p.exists():
        assert json.loads(p.read_text(encoding="utf8"))==obj
    else:
        with p.open("x",encoding="utf8") as f:
            json.dump(obj,f,allow_nan=False,ensure_ascii=False,indent=2)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def inventory():
    torch.set_num_threads(1)
    out={}
    aliases={1:"sim_dfcan_best_20261207_201949.pth",2:"slssim_rcan_20261208_094224.pth"}
    for key,path,table in [("SIM",DB,"sim_runs"),("Task2",DB.with_name("experiments.db"),"runs")]:
        db=sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)
        db.row_factory=sqlite3.Row
        assert db.execute("pragma integrity_check").fetchone()[0]=="ok"
        runs=[]
        for row in db.execute(f"select * from {table} order by run_id"):
            r=dict(row)
            i=r["run_id"]
            if key=="SIM":
                r["metrics"]=[dict(x) for x in db.execute("""select eval_split,count(*) n,count(model_psnr) psnr,
                  count(model_ssim) ssim,count(squirrel_rse) rse,count(model_fwhm_px) width,
                  count(fg_episu) epis from sim_metrics where run_id=? group by eval_split""",(i,))]
                r["corrections"]=[dict(x) for x in db.execute("select * from sim_run_corrections where run_id=?",(i,))]
            runs.append(r)
            if not r["ckpt_path"]: continue
            p=PROJECT_ROOT/r["ckpt_path"]
            r["direct"]=p.is_file()
            if not p.is_file() and key=="SIM" and i in aliases:
                p=next((PROJECT_ROOT/"model/Task3").rglob(aliases[i]))
                r["candidate_only"]=p.relative_to(PROJECT_ROOT).as_posix()
            if not p.is_file(): continue
            r["sha256"]=sha(p)
            try:
                ck=torch.load(p,map_location="cpu",weights_only=True)
                state=ck.get("model_state_dict",ck.get("state_dict",ck))
                tensors=[v for v in state.values() if torch.is_tensor(v)]
                r["tensor_count"]=len(tensors)
                r["finite"]=bool(tensors) and all(bool(torch.isfinite(v).all()) for v in tensors)
                r["config"]={k:v for k,v in ck.items() if isinstance(v,(str,int,bool,float)) and k not in ("rng",)}
                r["snapshots"]=len(ck.get("posterior_snapshots") or [])
                del ck,state,tensors
            except Exception as e:
                r["error"]=str(e)[:300]
        print(key,len(runs),[(r["run_id"],str(r.get("error"))[:65]) for r in runs if r["ckpt_path"] and not r.get("finite")])
        out[key]=dict(db_sha=sha(path),runs=runs)
        db.close()
    history={}
    for rev in subprocess.check_output(["git","log","--format=%H","--","db/sim_experiments.db"],cwd=PROJECT_ROOT).decode().split():
        q=sqlite3.connect(":memory:")
        q.deserialize(subprocess.check_output(["git","show",rev+":db/sim_experiments.db"],cwd=PROJECT_ROOT))
        history[rev]=[i for i, in q.execute("select run_id from sim_runs order by run_id")]
        q.close()
    out["history"]=history
    save("runs",out)


def splits():
    out={}
    for folder in sorted(DATA.glob("**/raw")):
        key=folder.parent.relative_to(DATA).as_posix()
        if key=="external_c53":continue
        rows={}
        for p in sorted(folder.glob("*.tif")):
            row={"cell":p.stem.split("_level")[0]}
            for t in ["raw","gt"]:
                x=tifffile.imread(folder.parent/t/p.name)
                row[t]=hashlib.sha256(x.tobytes()).hexdigest()
            rows[p.name]=row
        print(key,len(rows),flush=True)
        out[key]=rows
    save("identities",out)


if __name__=="__main__":
    inventory()
    splits()
