"""Validate, summarize and optionally append completed frozen C34 results."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
from Task4.prepare_biotisr import CELLS, HOLDOUT
from db import sim_experiment_db as db

OUT = PROJECT_ROOT/"output/Task4/PI_sLSSIM/archive_records/c34"
PROTOCOL = PROJECT_ROOT / "log/2026-12-26_Task4_C34_BioTISR_protocol.md"
KEYS = ("old_psnr","old_ssim","psnr","ssim","pearson","band","fg_rmse","rse",
        "model_fwhm_px","gt_fwhm_px","fixed_psnr","fixed_ssim")
CONTRASTS = [(f"r{m}_e{a}g{b}",f"r{m}_e{eq}g1") for m,eq in [(140,1),(139,0)]
             for a,b in [(1,1),(1,0),(0,1),(0,0)] if (a,b)!=(eq,1)]
CONTRASTS += [(name,base) for name in ("r140_e0g0","r140_e1g1","r139_e0g1","two_stage","full9")
              for base in ("wf","full9","two_stage") if name!=base]
CONTRASTS += [("r165","r162"),("r167","r168"),("r166","r162"),("r169","r162"),("r173","r162")]


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(path,obj):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_checked(group):
    data=load(OUT/f"{group}_fields.json")
    assert data["protocol"]==sha(PROTOCOL)
    assert data["code"]==sha(Path(__file__).with_name("eval_c34_biotisr.py"))
    rows=data["rows"]
    assert len(rows)==54 and {r["cell"] for r in rows}==set(CELLS)|set(HOLDOUT)
    assert len({r["file"] for r in rows})==54
    assert [r["cell"] for r in rows[:10]]==list(CELLS)
    assert [r["cell"] for r in rows[10:]]==list(HOLDOUT)
    assert {r["cell"] for r in rows if r["sorted44"]}==set(sorted(set(CELLS)|set(HOLDOUT))[10:])
    for r in rows:
        assert r["c20"]==(r["cell"] in HOLDOUT)
        assert r["scores"].keys()==data["jobs"].keys()
        for name,v in r["scores"].items():
            assert ("fixed_psnr" in v)==r["c20"]
            assert all(np.isfinite(v[k]) for k in ("old_psnr","old_ssim","psnr","ssim","rmse","rse","fg_rmse"))
            if name!="black":
                assert v["pearson"] is not None and v["band"] is not None
            assert (v["model_fwhm_px"] is None)==(v["gt_fwhm_px"] is None)
    return data


def summarize(data):
    out={}
    for split in ("all54","c20","sorted44","dev10"):
        rows=[r for r in data["rows"] if split=="all54" or
              (not r["c20"] if split=="dev10" else r[split])]
        means={}
        pairs={}
        keys=[k for k in KEYS if not k.startswith("fixed_") or split=="c20"]
        for name in data["jobs"]:
            means[name]={}
            for k in keys:
                values=[r["scores"][name][k] for r in rows if r["scores"][name][k] is not None]
                means[name][k]=float(np.mean(values)) if values else None
                if k=="model_fwhm_px":
                    means[name]["fwhm_n"]=len(values)
        bootstrap=np.random.default_rng(42).integers(0,len(rows),(10000,len(rows)))
        for a,b in CONTRASTS:
            if a not in means or b not in means:
                continue
            pair=pairs[a+"-vs-"+b]={}
            for k in keys:
                if "fwhm" in k:
                    continue
                delta=np.array([r["scores"][a][k]-r["scores"][b][k] for r in rows])
                pair[k]=dict(delta=float(delta.mean()),positive=int((delta>0).sum()),
                             median=float(np.median(delta)),ci95=np.quantile(delta[bootstrap].mean(1),[.025,.975]).tolist())
        out[split]=dict(n=len(rows),means=means,pairs=pairs)
    return out


def register(name, data):
    src=data["jobs"][name]
    tag="c34_biotisr_"+name
    rel=None
    with sqlite3.connect(db.SIM_DB_PATH.as_uri()+"?mode=ro",uri=True) as conn:
        matches=conn.execute("SELECT run_id FROM sim_runs WHERE model_name=?",(tag,)).fetchall()
        if src:
            rel=conn.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?",(src,)).fetchone()[0]
            assert sha(PROJECT_ROOT / rel)==data["source"][str(src)]["sha"]
    if len(matches)>1:
        raise RuntimeError(tag)
    if matches:
        rid=matches[0][0]
    else:
        rid=db.log_sim_run(model_name=tag,task_tag="Task4_C34_BioTISR",scale=1,num_frames=9,
            epochs=0,lr=0.,ckpt_path=rel,loss_config=f"run_type=eval_only; source={src or name}; {name}; nonnegative p1-p99.9 per image; WF2; paired widths")
    with sqlite3.connect(db.SIM_DB_PATH.as_uri()+"?mode=ro",uri=True) as conn:
        done={r[0] for r in conn.execute("SELECT sample_name FROM sim_metrics WHERE run_id=?",(rid,))}
    for r in data["rows"]:
        if r["file"] in done:
            continue
        v=r["scores"][name]
        db.log_sim_metric(run_id=rid,sample_name=r["file"],eval_split="biotisr_c20_44" if r["c20"] else "biotisr_c19_10",
            widefield_psnr=r["scores"].get("wf",{}).get("psnr"),model_psnr=v["psnr"],
            model_ssim=v["ssim"],model_nrmse=v["rmse"],squirrel_rse=v["rse"],
            model_fwhm_px=v["model_fwhm_px"],gt_fwhm_px=v["gt_fwhm_px"])
    with sqlite3.connect(db.SIM_DB_PATH.as_uri()+"?mode=ro",uri=True) as conn:
        got=conn.execute("""SELECT sample_name,eval_split,model_psnr,model_ssim,model_nrmse,
            squirrel_rse,model_fwhm_px,gt_fwhm_px FROM sim_metrics WHERE run_id=?""",(rid,)).fetchall()
    expected={(r["file"],"biotisr_c20_44" if r["c20"] else "biotisr_c19_10",
        *(r["scores"][name][k] for k in ("psnr","ssim","rmse","rse","model_fwhm_px","gt_fwhm_px"))) for r in data["rows"]}
    assert len(got)==54 and set(got)==expected
    audit=subprocess.run([sys.executable,"-B","-X","utf8",str(PROJECT_ROOT/"db/sim_experiment_db.py"),"--audit"],
                        capture_output=True,encoding="utf8",check=True).stdout
    print(rid,name,[s for s in audit.splitlines() if "异常" in s],flush=True)
    if "未登记异常: 0)" not in audit or "训练 run 异常缺失: 0)" not in audit:
        raise RuntimeError("Review concurrent writers before resuming")
    return rid


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--group",choices=["core","extra"],default="core")
    ap.add_argument("--append",action="store_true")
    args=ap.parse_args()
    data=read_checked(args.group)
    out=summarize(data)
    dump(OUT/f"{args.group}_summary.json",out)
    for n,v in out["all54"]["means"].items():
        print(n,*(round(v[k],5) if v[k]!=None else "-" for k in KEYS[:8]))
    if args.append:
        ids={name:register(name,data) for name in data["jobs"]}
        dump(OUT/f"{args.group}_runs.json",ids)
        index=["# C34 · BioTISR","", "C19 development 10 + C20 repeat 44. sorted44 is historical sensitivity only."]
        for group in ("core","extra"):
            if not (OUT/f"{group}_runs.json").exists():
                continue
            index += ["",f"## [{group} fields]({group}_fields.json) · [summary]({group}_summary.json)",""]
            index += [f"- {tag} → eval_only Run {rid}" for tag,rid in load(OUT/f"{group}_runs.json").items()]
        (OUT/"INDEX.md").write_text("\n".join(index)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
