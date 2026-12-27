"""C44 independent integrity, field identity, subgroup and baseline checks."""
from report_c44_bridge import ROOT,A,M,KEYS,REAL,SIM,rows,sha,save,stats,read,np,Path
import sqlite3,hashlib


def main():
    db=ROOT/"db/sim_experiments.db"
    assert sha(db)==M["db"]
    con=sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)
    assert con.execute("pragma quick_check").fetchone()[0]=="ok"
    assert con.execute("select count(*),max(run_id) from sim_runs").fetchone()==(215,218)
    verified={}
    for rid in [int(k) for k in M["models"]]+[214,216,218]:
        rel=con.execute("select ckpt_path from sim_runs where run_id=?",(rid,)).fetchone()[0]
        digest=sha(ROOT/rel)
        ref=M["models"].get(str(rid))
        if ref:
            assert digest==ref["sha"] and rel==ref["path"]
        else:
            r=read("../c39/c39_single_w018_retrain_s%d.json"%{214:42,216:123,218:2026}[rid])
            assert r["sha256"]==digest and r["run_id"]==rid
        verified[str(rid)]=digest
    con.close()
    manifest=read("../c34_review/external.json")["manifest"]
    assert {x["file"] for x in rows("C20",44)}=={x["file"] for x in manifest if x["c20"]}
    assert {x["file"] for x in rows("CCPs",12)+rows("Lysosomes",12)}=={p.name[:-5] for p in (A.parent/"c38/external").glob("*.tif.json")}
    val={x["file"]:x for x in rows("val",34)}
    for x in rows("BioSR_MT",8):
        assert val[x["file"]]["raw"]==x["raw"]
    stress=rows("stress",16)
    for key,n in dict(stress=16,val=34,**REAL).items():
        folder=ROOT/"datasets/Task4"/dict(stress="val_stress/snr_very_low",val="biosr4/val",BioSR_MT="biosr4/val",
                                         C20="external_biotisr",CCPs="external_c38",Lysosomes="external_c38")[key]
        for x in rows(key,n):
            for sub in ["raw","gt"]:
                assert sha(folder/sub/x["file"])==x[sub]
    groups={}
    for structure in ["CCPs","Microtubules"]:
        x=[r for r in stress if r["file"].startswith(structure)]
        assert len(x)==8
        v={k:np.array([r["scores"]["original"][k] for r in x]) for k in KEYS}
        groups[structure]={k:stats(a) for k,a in v.items()}
        groups[structure]["Two-MW_no_hf"]=stats(v["Two"]-v["MW_no_hf"])
    sym=read("symmetry.json")
    assert sym["code"]==sha(Path(__file__).with_name("audit_c44_symmetry.py"))
    ctrl={}
    for name,t in sym["rows"].items():
        ctrl[name]={}
        for k in ["algebra"]+KEYS:
            a=np.array([p[k] for r in t for p in r] if name in SIM else t[k]).reshape(-1,2)
            ctrl[name][k]=dict(mean=a.mean(0).tolist(),maximum=a.max(0).tolist())
    old=[]
    for r in rows("probe_weights",60):
        path=A.parent/"c40/pairs"/("%02d.json"%r["idx"])
        assert sha(path)==r["source"]
        for x in read(path)["rows"]:
            if x["mode"] in ("given","target"):
                u=r["rows"][str(x["photons"])]["scores"][x["mode"]]
                old.extend(abs(m["cosine"]-n["cosine"]) for m,n in zip(x["scores"],u))
    assert len(old)==720
    for p in sorted((A/"exchange").glob("*.json")):
        assert read(p)["source"]==sha(A/"probe_stress"/p.name)
    assert len(list((A/"exchange").glob("*.json")))==16
    for key in SIM:
        assert max(r["dc"] for r in rows(key,12))<1e-6
    # Keep the pre-extension digest independently reproducible.
    files=[p for p in A.rglob("*.json") if p.name not in ("verification.json","single50.json")
           and p.parent.name!="single50"]
    files.sort(key=lambda p:p.relative_to(A).as_posix())
    checks={p.relative_to(A).as_posix():sha(p) for p in files}
    sig=hashlib.sha256("".join(k+"\t"+v+"\n" for k,v in checks.items()).encode()).hexdigest()
    save("verification.json",dict(db=M["db"],weights=verified,subgroups=groups,controls=ctrl,
                                  max_c40_delta=max(old),records=checks,fingerprint=sig))
    print(len(files),sig)


if __name__=="__main__":
    main()
