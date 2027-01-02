"""Check the paired records, append-only sidecars and immutable source hashes."""
from report_plan_history import D, PROJECT_ROOT, DB, AR, SPLITS, NAMES, json, sqlite3, np, sha, save
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def verify():
    runs=read(D/"runs.json")
    for key,path in [("SIM",DB),("Task2",DB.with_name("experiments.db"))]:
        assert sha(path)==runs[key]["db_sha"]
    for r in runs["SIM"]["runs"]:
        if r["ckpt_path"]:
            assert r["finite"] and sha(PROJECT_ROOT/r.get("candidate_only",r["ckpt_path"]))==r["sha256"]
    db=sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)
    assert db.execute("select count(*) from sim_metrics").fetchone()[0]==8495
    assert not db.execute("select run_id from sim_metrics except select run_id from sim_runs").fetchall()
    assert not db.execute("select run_id from sim_metrics group by run_id,eval_split,sample_name having count(*)>1").fetchall()
    assert not db.execute("pragma foreign_key_check").fetchall()
    holes={}
    links=read(D/"evidence.json")["links"]
    for i in [*range(136,150),*range(152,166)]:
        pairs=db.execute("""select sample_name,metric_id,model_psnr,model_ssim from sim_metrics
                 where run_id=? and eval_split='biosr4_val' and squirrel_rse is null""",(i,)).fetchall()
        assert len(pairs)==34
        if i<=157:
            p=AR/"c50_optics_review"/f"run_{i}.json"
            rows=read(p)["rows"]
            assert len(rows)==34 and {(x["sample_name"],x["metric_id"]) for x in rows}=={x[:2] for x in pairs}
            assert all(x["run_id"]==i and all(np.isfinite(x[k]) for k in ("squirrel_rse","model_fwhm_px","gt_fwhm_px")) for x in rows)
            rec={"sidecar":True}
        else:
            p=PROJECT_ROOT/next(v for v in links[str(i)] if v.endswith(".json"))
            rows=read(p)["biosr4_val_rows"]
            keyed={x["file"]:x for x in rows}
            assert len(rows)==len(keyed)==34 and read(p)["run_id"]==i
            delta=np.abs([[keyed[n]["psnr"]-ps,keyed[n]["ssim"]-ss] for n,_,ps,ss in pairs]).max(0)
            assert max(delta)<1.e-5
            rec={"sidecar":False,"max_abs_delta_psnr_ssim":delta.tolist(),"keys":list(rows[0])}
        holes[i]=dict(rec,source=p.relative_to(PROJECT_ROOT).as_posix(),sha256=sha(p))
    save("optics_status",{str(k):v for k,v in holes.items()})
    db.close()
    print("DB, weights, sidecars and archived PSNR/SSIM verified")


def complete():
    bridge=AR/"c44_oe_bridge"
    stamp=sha(bridge/"manifest.json")
    for split,src in [("val","val"),("snr_very_low","stress")]:
        for name in NAMES:
            dest=D/split/(name+".json")
            p=bridge/src/dest.name
            row=read(dest)
            old=read(p)
            assert row["reused"]==sha(p) and old["stamp"]==stamp
            assert all(old[k]==row[k] for k in ("raw","gt","file"))
            for k,v in old["scores"]["original"].items():
                assert row["scores"]["original"][k]==v
    for suite in ["same_orient_phase_shift","off_axis_angle"]:
        for j in range(12):
            p=bridge/suite/f"{j:02}.json"
            row=read(D/suite/p.name)
            old=read(p)
            assert old["stamp"]==stamp and row["source"]==sha(p)
            for mode in ["original","reverse","dc"]:
                assert all(row["scores"][mode][k]==v for k,v in old["scores"][mode].items())
    for j in range(18):
        p=AR/"c54_response/fields"/f"{j:02}_900_8.json"
        r=read(D/"response"/f"{j:02}.json")
        assert r["source"]==sha(p) and len(r["rows"])==25
        for t,s in zip(read(p)["rows"],r["rows"],strict=True):
            assert (s["kind"],s["value"])==(t["kind"],t["value"])
            assert all(s["scores"][k]==v for k,v in t["scores"].items())
            assert len(s["scores"])==5
            assert all(len(v)==3 and all(np.isfinite(m["cosine"]) for m in v) for v in s["scores"].values())
    assert all(read(p)["code"]==sha(Path(__file__).with_name("audit_plan_extra.py")) for p in (D/"bands").glob("*.json"))
    files=[p for p in D.rglob("*.json") if p!=D/"manifest.json"]
    files+=list(Path(__file__).resolve().parent.glob("*plan*.py"))
    files+=[D/"RUNS.md",D/"INDEX.md"]
    save("manifest",{p.relative_to(PROJECT_ROOT).as_posix():sha(p) for p in sorted(files)})
    print("C44 and C54 copies checked. Manifest entries",len(files))


if __name__=="__main__":
    import sys
    verify()
    if "--inventory-only" not in sys.argv:
        complete()
