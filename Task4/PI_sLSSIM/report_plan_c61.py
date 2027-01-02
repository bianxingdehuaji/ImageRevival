"""Field-paired C61 means, stress gaps, simulation controls and C60 replay."""
from report_plan_history import *
from pathlib import Path

GROUPS=["Full9","Two","Full_MW","MW_no_hf","Aniso","C50"]
METS=["PSNR","SSIM","Pearson","HF15","HF22","WF_RSE"]
ROOT=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def stress():
    out=dict(groups=GROUPS,metrics=METS,splits={},names=NAMES)
    tests={}
    extra={}
    inputs={}
    for split in SPLITS:
        rows=[read(D/split/(name+".json")) for name in NAMES]
        for row,name in zip(rows,NAMES):
            assert row["file"]==name
            base=DATA/("biosr4/val" if split=="val" else "val_stress/"+split)
            for k in ["gt","raw"]:
                assert row[k]==sha(base/k/name)
            assert row["code"]==sha(ROOT/("audit_plan_extra.py" if split=="val" else "audit_plan_c61.py"))
        x=np.array([[r["scores"]["original"][g] for g in GROUPS] for r in rows])
        assert x.shape==(16,6,3,6) and np.isfinite(x).all()
        inputs[split]=x
        if split=="val":
            baseline=x
            diffs=[]
            for name,y in zip(NAMES,x):
                s=read(AR/"c52_cross/fields"/(name+".json"))["scores"]
                for key,i,j in [("classic",5,1),("triad",4,0)]:
                    diffs.append(np.abs(y[i][:,[0,1,3,4]]-s[key][j]))
            out["replay_max"]=np.max(diffs,axis=(0,1)).tolist()
        cond=out["splits"][split]=dict(means=x.mean((0,2)).tolist(),delta_vs_val=(x-baseline).mean((0,2)).tolist(),
            by_seed=x.mean(0).tolist(),ccps=x[:8].mean((0,2)).tolist(),mt=x[8:].mean((0,2)).tolist(),contrasts={})
        for u,v in [(5,4),(3,1)]:
            for m in (0,4):
                tag=GROUPS[u]+"-"+GROUPS[v]+"_"+METS[m]
                gap=x[:,u,:,m]-x[:,v,:,m]
                entry=stat(gap.mean(1))
                entry["seeds"]=gap.mean(0).tolist()
                cond["contrasts"][tag]=entry
                tests[split+tag]=entry
        print(split,x.mean((0,2))[:,[0,4]].round(5).tolist())
    holm(tests)
    # Post-hoc checks. Use paired fields for the change across the two protocols.
    for arm in (2,3,5):
        for m in (0,4):
            gaps=[]
            for split in ("snr_low","snr_very_low"):
                x=inputs[split]
                gaps.append(x[:,arm,:,m]-x[:,1,:,m])
            for label,gap in zip(("120","45","45-120"),[*gaps,gaps[1]-gaps[0]]):
                d=gap.mean(1)
                extra[f"{GROUPS[arm]}-Two_{METS[m]}_{label}"]=dict(stat(d),seeds=gap.mean(0).tolist(),
                    ccps=float(d[:8].mean()),mt=float(d[8:].mean()))
    holm(extra)
    out["posthoc_noise"]=extra
    save("matrix",out)


def controls():
    out={}
    for tag in ["same_orient_phase_shift","off_axis_angle","response"]:
        files=sorted((D/tag).glob("*.json"))
        records=[read(f) for f in files]
        assert all(r["code"]==sha(ROOT/"audit_plan_controls.py") for r in records)
        if tag=="response":
            assert len(records)==18
            for r in records:
                assert r["source"]==sha(AR/"c54_response/fields"/f"{r['j']:02}_900_8.json")
            res={}
            for kind,v in [("base",0),("radius",4),("angle",2),("phase",1)]:
                y=np.array([[[[s["cosine"] for s in a["scores"][m]] for m in GROUPS[1:]]
                   for a in r["rows"] if a["kind"]==kind and abs(a["value"])==v] for r in records]).mean((1,3))
                if kind=="base":
                    base=y
                res[kind]=dict(mean=y.mean(0).tolist(),drop=[stat(d) for d in (base-y).T])
            out[tag]=res
        else:
            assert len(records)==12
            assert all(r["source"]==sha(AR/"c44_oe_bridge"/tag/f.name) for r,f in zip(records,files))
            x=np.array([[[[s["cosine"] for s in r["scores"][mode][g]] for g in GROUPS] for mode in ("original","reverse","dc")] for r in records])
            assert x.shape==(12,3,6,3)
            out[tag]=x.mean((0,3)).T.tolist()
    save("controls",out)


def bands():
    results={}
    for k in read(D/"early.json")["groups"]:
        r=read(D/"bands"/(k+".json"))
        assert r["files"]==NAMES
        x=np.array(list(r["scores"].values()))
        assert np.isfinite(x).all() and x.shape==(3,16,4)
        results[k]=x.mean(0)
    save("bands_summary",dict(means={k:x.mean(0).tolist() for k,x in results.items()},
        max_drift=max(abs(np.array(list(read(f)["scores"].values()))[:,:,1]).max() for f in (D/"bands").glob("*.json")),
        gaps={u+"-"+v:[stat(y) for y in (results[u]-results[v])[:,2:].T] for u,v in [
            ("block","shuffle"),("block","L1"),("P7","P5"),("P5","P2"),("Hess","L1"),("Sparse","L1"),("pixel","L1")]}))


if __name__=="__main__":
    controls()
    stress()
    bands()
