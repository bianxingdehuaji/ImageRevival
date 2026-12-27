"""Rebuild C44 summaries solely from archived records. Pair fields before resampling."""
import json,hashlib
import numpy as np
from pathlib import Path
from itertools import combinations

ROOT=Path(__file__).resolve().parents[2]
A=ROOT/"output/Task4/PI_sLSSIM/archive_records/c44_oe_bridge"
def read(path):
    return json.loads((A/path).read_text(encoding="utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name,r):
    p=A/name
    body=json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2)
    if p.exists():
        assert read(p)==json.loads(body)
    else:
        with p.open("x",encoding="utf8") as out:
            out.write(body)


M=read("manifest.json")
KEYS=list(M["runs"])
REAL={"BioSR_MT":8,"C20":44,"CCPs":12,"Lysosomes":12}
SIM=["same_orient_phase_shift","off_axis_angle"]
DIMS=["PSNR","SSIM","Pearson","HF15","HF22","WF_RSE"]


def rows(key,n):
    files=sorted((A/key).glob("*.json"))
    assert len(files)==n,(key,len(files))
    r=[read(p) for p in files]
    if key.startswith("probe_"):
        assert all(x["code"]==sha(Path(__file__).with_name("audit_c44_mechanism.py")) for x in r)
    else:
        assert all(x["stamp"]==sha(A/"manifest.json") for x in r)
    return r


def stats(a):
    assert np.isfinite(a).all()
    f=a.mean(1)
    idx=np.random.default_rng(42).integers(len(f),size=(10000,len(f)))
    ci=np.quantile(f[idx].mean(1),[.025,.975],axis=0)
    return dict(n=len(f),mean=f.mean(0).tolist(),ci=ci.tolist(),wins=(f>0).sum(0).tolist(),
                seeds=a.mean(0).tolist())


def bridge():
    res={}
    for split,n in dict(val=34,stress=16,**{k:12 for k in SIM},**REAL).items():
        r=rows(split,n)
        base=split in ("val","stress")
        sim=split in SIM
        labels=DIMS if base else ["cosine","raw_margin","hit"] if sim else DIMS[3:5]
        data={}
        if not sim:
            assert len({v["file"] for v in r})==n
        else:
            assert {x["idx"] for x in r}==set(range(n))
        for key in KEYS:
            def arr(mode):
                t=[v["scores"][mode][key] for v in r]
                if sim:
                    t=[[[s[m] for m in labels] for s in z] for z in t]
                x=np.array(t)
                assert x.shape==(n,3,len(labels))
                return x
            data[key]={"original":arr("original")}
            if not base:
                for mode in ("reverse","dc"):
                    data[key][mode]=arr(mode)
                    data[key]["d_"+mode]=arr("original")-arr(mode)
        if split in REAL:
            for v in r:
                p=A.parent/"c36/hifi_transfer"/(v["file"]+".json")
                assert v["source"]==sha(p)
            previous={}
            for k,folder in [("Aniso","c41"),("Two","c42/two")]:
                prev=[read("../"+folder+"/fields/"+v["file"]+".json") for v in r]
                previous[k]=max(float(np.abs(data[k][m]-np.array([x["scores"][m] for x in prev])).max()) for m in ("original","reverse","dc"))
        else:
            previous={}
        if sim:
            old={(x["idx"],x["run"],x["mode"]):x["cosine"] for x in read("../c37/conventions.json")["rows"] if x["suite"]==split}
            previous["Aniso"]=max(abs(x["scores"][m]["Aniso"][i]["cosine"]-old[x["idx"],rid,m])
                                  for x in r for m in ("original","reverse","dc") for i,rid in enumerate(M["runs"]["Aniso"]))
        methods={k:{m:stats(v) for m,v in grp.items()} for k,grp in data.items()}
        paired={a+"-"+b:{m:stats(v-data[b][m]) for m,v in data[a].items() if m in ("original","d_dc","d_reverse")}
                for a,b in combinations(KEYS,2)}
        res[split]=dict(metrics=labels,methods=methods,paired=paired,max_previous_error=previous,
                        max_dc=max(x["dc"] for x in r) if sim else None)
    save("bridge.json",res)


def weight():
    records=rows("probe_weights",60)
    assert [r["idx"] for r in records]==list(range(60))
    result={}
    for ph in ["300","900"]:
        g=[r["rows"][ph] for r in records]
        diag={}
        for mode in ("target","given"):
            diag[mode]=np.array([[[q[mode]["share"],q[mode]["before"],q[mode]["other"],
                                   q[mode]["w"][r["axis"]],q[mode]["coh"][r["axis"]]] for q in x["pairs"]]
                                 for r,x in zip(records,g)]).mean(1)[:,None,:]
        scores={mode:np.array([[[s["cosine"],s["raw_margin"]] for s in x["scores"][mode]] for x in g]) for mode in g[0]["scores"]}
        gap=scores["target"]-scores["given"]
        swap=(scores["given_target_weights"]-scores["given"]+scores["target"]-scores["target_given_weights"])/2
        drop=diag["target"]-diag["given"]
        result[ph]=dict(diag_columns=["share","preclip_share","other_coh","target_weight","target_coh"],
                        diag={k:stats(v) for k,v in diag.items()},drop=stats(drop),score_columns=["cosine","margin"],
                        scores={k:stats(v) for k,v in scores.items()},gap=stats(gap),weight_effect=stats(swap),
                        remaining=stats(gap-swap),corr=float(np.corrcoef(drop[:,0,0],gap.mean(1)[:,0])[0,1]))
    save("orientation.json",result)


def stress():
    r=rows("probe_stress",16)
    assert {x["file"] for x in r}=={x["file"] for x in rows("stress",16)}
    inputs={k:stats(np.array([x["inputs"][k] for x in r])[:,None,:]) for k in r[0]["inputs"]}
    scores={k:np.array([x["scores"][k] for x in r]) for k in r[0]["scores"]}
    lo=scores["triad_minmax"]
    hi=scores["prior_p"]
    norm=(scores["triad_p"]-lo+hi-scores["prior_minmax"])/2
    carrier=hi-lo-norm
    interaction=hi-scores["prior_minmax"]-scores["triad_p"]+lo
    gap=hi[:,0]-lo[:,1]
    scale=norm.mean(1)
    frequency=carrier.mean(1)
    residual=gap-scale-frequency
    methods={m:{k:stats(v[:,j]) for k,v in dict(**scores,norm=norm,carrier=carrier,interaction=interaction).items()}
             for j,m in enumerate(["Two","single18"])}
    err=[]
    for x in r:
        f=x["file"]+".json"
        t=read("stress/"+f)["scores"]["original"]["Two"]
        s=read("../c39/fields/snr_very_low/"+f)["scores"]
        err.append([np.max(np.abs(np.array(x["scores"]["prior_p"][0])[:,0]-np.array(t)[:,0])),
                    np.max(np.abs(np.array(x["scores"]["triad_minmax"][1])[:,0]-[s["single_w018_retrain_s"+str(i)]["psnr"] for i in M["seeds"]]))])
    save("factorial.json",dict(input_columns=["mean","std","p99","max","compression","saturated","p9995_over_max","min_over_max"],
        inputs=inputs,metrics=["PSNR","HF22"],methods=methods,mean_k_bins=float(np.mean([x["displacement"] for x in r])),
        max_psnr_error=np.max(err,0).tolist(),decomposition={k:stats(v) for k,v in dict(gap=gap,scale=scale,carrier=frequency,residual=residual).items()}))


if __name__=="__main__":
    import sys
    assert sha(ROOT/"db/sim_experiments.db")==M["db"]
    assert all(sha(ROOT/r["path"])==r["sha"] for r in M["models"].values())
    assert sha(Path(__file__).with_name("audit_c44_bridge.py"))==M["code"]
    for fn in (weight,stress,bridge):
        if len(sys.argv)==1 or fn.__name__ in sys.argv[1:]:
            fn()
            print(fn.__name__,"verified")
