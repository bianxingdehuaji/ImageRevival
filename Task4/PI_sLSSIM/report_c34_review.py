"""C34 reviewer statistics. Average seeds within fields before resampling."""
import json
from pathlib import Path
import sqlite3
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "output/Task4/PI_sLSSIM"
ARCH = OUT / "archive_records/c34_review"


def read(p):
    return p.read_text(encoding="utf8")


def load(p):
    return json.loads(read(p))


def paired(v):
    means = v.mean(axis=1)
    idx = np.random.default_rng(42).integers(len(v),size=(10000,len(v)))
    return dict(delta=means.mean(0).tolist(),seed_delta=v.mean(0).tolist(),
                wins=(means>0).sum(0).tolist(),n=len(v),
                ci95=np.quantile(means[idx].mean(1),[.025,.975],axis=0).tolist())


def summary(arr,labels):
    return {k:dict(mean=arr[:,j].mean((0,1)).tolist(),
                   by_seed=arr[:,j].mean(0).tolist(),
                   aniso_minus=paired(arr[:,-1]-arr[:,j]))
            for j,k in enumerate(labels)}


def biosr(meta):
    db = sqlite3.connect((PROJECT_ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    data = []
    keys = []
    stress = {}
    for group in meta["runs"]:
        seeds = []
        for i in group:
            rows = db.execute("SELECT sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics WHERE run_id=? ORDER BY sample_name",(i,)).fetchall()
            keys = keys or [r[0] for r in rows]
            assert len(set(keys))==34 and keys==[r[0] for r in rows]
            seeds.append([r[1:3] for r in rows])
            if i in (162,163,164,173,195,197):
                rec = load(next(OUT.rglob(meta["sha"][str(i)][0]+".json")))
                assert rec["run_id"]==i
                stress[i] = rec["val_stress_summary"]
                if i in (173,195,197):
                    assert rec["c24_4"]["hits"]==24
                    actual = sorted([(r["file"],r["psnr"],r["ssim"],r["nrmse"],r["rse"]) for r in rec["biosr4_val_rows"]])
                    assert actual==rows
        data.append(seeds)
    db.close()
    arr = np.transpose(np.array(data),(2,0,1,3))
    result = summary(arr,meta["methods"])
    result["stress"] = stress
    result["leave_out"] = {k:paired((arr[:,-1]-arr[:,1])[[not f.startswith(k+"_") for f in keys]])
                           for k in sorted({s.split("_")[0] for s in keys})}
    return result


def phase():
    rows = load(ARCH/"phase.json")["rows"]
    assert len(rows)==2160
    out = {}
    for r in rows:
        key = f"{r['suite']}_{r['run']}_{r['deg']}_{int(r['flip'])}"
        out.setdefault(key,[]).append([r["hit"],r["cosine"],r["raw_margin"]])
    assert len(out)==180 and all(len(v)==12 for v in out.values())
    return {k:[int(sum(x[0] for x in v)),*np.mean(v,0)[1:].tolist()] for k,v in out.items()}


def calibration(meta):
    out = {}
    base = load(ARCH/"phase.json")
    for axis,levels in (("deg",[0,1,3,5]),("angle_deg",[.25,.5]),("radial_percent",[.5,1,2])):
        rec = base if axis=="deg" else load(ARCH/f"{axis}.json")
        assert rec["sha"]==meta["sha"] and rec["code"]==meta["code"]
        for suite in sorted({r["suite"] for r in base["rows"]}):
            for name,runs in zip(meta["methods"][3:],meta["runs"][3:]):
                for v in levels:
                    vals = [r for r in rec["rows"] if r["suite"]==suite and r["run"] in runs
                            and not r.get("flip") and r.get("deg",0) is not None
                            and abs(r.get("deg",r.get("offset")))==v]
                    n = 36 if not v else 72
                    assert len(vals)==len({(r["idx"],r["run"],r.get("deg",r.get("offset"))) for r in vals})==n
                    out[f"{suite}_{name}_{axis}_{v}"] = dict(
                        n=n, hits=int(sum(r["hit"] for r in vals)),
                        cosine=float(np.mean([r["cosine"] for r in vals])),
                        by_seed=[float(np.mean([r["cosine"] for r in vals if r["run"]==i])) for i in runs])
    return out


def external(meta):
    rows = meta["manifest"]
    assert len(rows)==54 and sum(r["c20"] for r in rows)==44 and len(set(r["cell"] for r in rows))==54
    a = np.array([load(ARCH/f"cell_{r['cell']:03d}.json") for r in rows])
    assert a.shape==(54,5,3,8) and np.isfinite(a).all()
    out = {}
    for key in ["all","c20","sorted44"]:
        t = a if key=="all" else a[[r[key] for r in rows]]
        results = summary(t,meta["methods"])
        results["mw_vs_two"] = paired(t[:,3]-t[:,1])
        results["mw_vs_full"] = paired(t[:,3]-t[:,0])
        out[key] = results
    return out


def influence(meta):
    pairs = []
    for r in meta["manifest"]:
        if r["c20"]:
            t = np.array(load(ARCH/f"cell_{r['cell']:03d}.json"))
            pairs.append((float((t[4,:,3]-t[3,:,3]).mean()),r["cell"]))
    pairs.sort()
    v = np.array([x for x,i in pairs])
    assert len(v)==44
    return dict(ordered_delta_cell=pairs,median=float(np.median(v)),
                trim4each=float(v[4:-4].mean()),top5_share=float(v[-5:].sum()/v.sum()),
                without_top5=float(v[:-5].mean()))


if __name__=="__main__":
    meta = load(ARCH/"external.json")
    result = dict(biosr=biosr(meta),phase=phase(),external=external(meta),calibration=calibration(meta))
    serialized = json.dumps(result,indent=2,allow_nan=False)
    dest = ARCH/"summary.json"
    if dest.exists():
        assert json.loads(serialized)==load(dest)
    else:
        with dest.open("x",encoding="utf8") as f:
            f.write(serialized)
    p = ARCH/"influence.json"
    data = json.dumps(influence(meta),indent=2,allow_nan=False)
    if p.exists():
        assert load(p)==json.loads(data)
    else:
        with p.open("x",encoding="utf8") as f:
            f.write(data)
