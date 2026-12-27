"""Summaries of C35--38. No reload of model state, no DB writes."""
from report_c34_review import np,paired,load,ARCH,Path,json
import argparse

AR = ARCH.parent


def rows(folder):
    return [load(p) for p in sorted((AR/folder).glob("*.tif.json"))]


def c35():
    out={}
    for name,n in [("hifi",78),("dart",68),("dart_rank1",52)]:
        records=rows("c35/"+name)
        assert len(records)==len({r["file"] for r in records})==n
        result={}
        for r in records:
            key=r["file"].split("_")[0]+"_"+r["file"][-6:-4]
            result.setdefault(key,[]).append(r["scores"])
        out[name]={s:dict(n=len(v),mean=np.mean(v,0).tolist()) for s,v in result.items()}
    test=load(AR/"c35/estimation.json")["rows"]
    out["signed_bins"]={}
    for key in sorted({r["suite"] for r in test}):
        for method in ("half","signed","rank1"):
            v=np.array([r["signed"] for r in test if r["suite"]==key and r["mode"]==method])
            assert v.shape==(24,3)
            out["signed_bins"][key+"_"+method]=[int((v<=1).sum()),float(np.median(v))]
    return out


def c36():
    out={}
    jobs=[rows("c36"+x) for x in ("","/reverse","/rank1")]
    assert all(len(v)==52 for v in jobs)
    assert all(a["file"]==b["file"]==d["file"] for a,b,d in zip(*jobs))
    for level,expected in [("04",8),("02",44)]:
        arr=[]
        for base,reverse,rank in zip(*jobs):
            if not base["file"].endswith(level+".tif"):
                continue
            arr.append([[[s[0] for s in r[method]] for method in ("two","aniso")]
                        for r in (reverse,base["half"],base["full"],rank)])
        # fields, carrier rules, methods, seeds
        a=np.array(arr)
        assert a.shape==(expected,4,2,3)
        out[level]=dict(mean=a.mean((0,3)).tolist(),rules=["classic","half","full","rank1"],
                        methods=["two","aniso"],native_gap=paired(a[:,1,1]-a[:,0,0]),
                        matched=[paired(a[:,j,1]-a[:,j,0]) for j in range(4)],
                        two_change=paired(a[:,1,0]-a[:,0,0]),
                        aniso_change=paired(a[:,0,1]-a[:,1,1]),
                        rank1_two=paired(a[:,3,0]-a[:,0,0]),
                        rank1_aniso=paired(a[:,3,1]-a[:,1,1]))
    shifted=load(AR/"c36/shifted.json")["rows"]
    assert len(shifted)==144
    out["shifted"]={}
    for label in ("same","off"):
        for photons in (300,900):
            for mode in ("given","blind","rank1"):
                v=[x for x in shifted if (x["label"],x["photons"],x["mode"])==(label,photons,mode)]
                assert len(v)==12
                vals=np.array([[z["cosine"] for z in x["scores"]] for x in v])
                out["shifted"][f"{label}_{photons}_{mode}"]=dict(mean=float(vals.mean()),
                    by_seed=vals.mean(0).tolist(),within_one=int((np.array([x["err"] for x in v])<=1).sum()))
    return out


def c37():
    r=load(AR/"c37/phase_steps.json")["rows"]
    assert len(r)==3888
    old={(x["suite"],x["idx"],x["run"],x["deg"]):x for x in load(ARCH/"phase.json")["rows"] if not x["flip"]}
    diffs=[abs(x["cosine"]-old[(x["suite"],x["idx"],x["run"],0 if x["mode"]=="given" else None)]["cosine"])
           for x in r if x["step"]==0]
    assert len(diffs)==432 and max(diffs)==0
    out=dict(levels=[0,.025,.05,.1,.2],max_dc=float(max(x["dc_relative"] for x in r)))
    for suite in sorted({x["suite"] for x in r}):
        for group in load(ARCH/"external.json")["runs"][3:]:
            for mode in ("given","blind"):
                out[f"{suite}_{group[0]}_{mode}"]=[float(np.mean([x["cosine"] for x in r if
                    x["suite"]==suite and x["run"] in group and x["mode"]==mode and abs(x["step"])==v]))
                    for v in out["levels"]]
    return out


def c38():
    perf=rows("c38")
    assert len(perf)==10
    t1,t2=np.array([[x["cpu_s"],x["gpu_s"]] for x in perf]).T
    result=dict(cpu_median=float(np.median(t1)),gpu_median=float(np.median(t2)),
                ratio_median=float(np.median(t1/t2)),peak_mib=max(x["delta_mib"] for x in perf),
                max_err=max(x["err"] for x in perf),max_rmse=max(x["rmse"] for x in perf))
    r=rows("c38/external")
    assert len(r)==24 and len({x["file"] for x in r})==24
    groups=load(ARCH/"external.json")["runs"]
    keys=["hf","pearson","sr_frc","hf_signed","upper_signed","rse","psnr","ssim"]
    result.update(keys=keys,methods=["two","MW","Aniso"])
    for name in ("CCPs","Lysosomes"):
        arr=np.array([[[[x["scores"][str(i)][k] for k in keys] for i in groups[j]] for j in (1,3,4)]
                      for x in r if x["file"].startswith(name)])
        assert arr.shape==(12,3,3,len(keys)) and np.isfinite(arr).all()
        result[name]=dict(means=arr.mean((0,2)).tolist(),aniso_two=paired(arr[:,2]-arr[:,0]),
                          mw_two=paired(arr[:,1]-arr[:,0]),aniso_mw=paired(arr[:,2]-arr[:,1]))
    return result


def hifi_transfer():
    records=rows("c36/hifi_transfer")
    assert len(records)==len({r["file"] for r in records})==76
    out={}
    for name,lev,n in [("Microtubules","04",8),("Microtubules","02",44),("CCPs","02",12),("Lysosomes","02",12)]:
        g=[r for r in records if r["file"].startswith(name) and r["file"].endswith(lev+".tif")]
        assert len(g)==n
        a=np.array([[r["two"],r["aniso"],[r["hifi"]]*3] for r in g])
        out[name+lev]=dict(methods=["two","Aniso","HiFi"],means=a.mean((0,2)).tolist(),
                           aniso_two=paired(a[:,1]-a[:,0]),aniso_hifi=paired(a[:,1]-a[:,2]))
    for method,n in [("hifi",24),("dart",12)]:
        r=rows("c38/"+method)
        assert len(r)==n
        for name in ("CCPs","Lysosomes"):
            g=[x for x in r if x["file"].startswith(name)]
            if not g:
                continue
            v=[]
            for x in g:
                primary=load(AR/"c38/external"/(x["file"]+".json"))["scores"]
                v.append([primary[str(i)]["hf"]-x["scores"][1] for i in [173,195,197]])
            out[method+"_"+name]=dict(mean=np.mean([x["scores"] for x in g],0).tolist(),
                                       native_aniso_minus=paired(np.array(v)))
    return out


def conventions():
    rows=load(AR/"c37/conventions.json")["rows"]
    baseline={(x["suite"],x["idx"],x["run"]):x for x in load(AR/"c37/phase_steps.json")["rows"]
              if x["step"]==0 and x["mode"]=="given"}
    assert len(rows)==1080 and len(baseline)==216
    out={}
    for suite in sorted({r["suite"] for r in rows}):
        for group in load(ARCH/"external.json")["runs"][3:]:
            part={}
            for mode in ("original","cycle","reverse","compensate","dc"):
                sel=[x for x in rows if x["suite"]==suite and x["mode"]==mode and x["run"] in group]
                assert len({(x["idx"],x["run"]) for x in sel})==len(sel)==36
                if mode=="original":
                    assert all(x["cosine"]==baseline[suite,x["idx"],x["run"]]["cosine"] for x in sel)
                part[mode]={k:float(np.mean([x[k] for x in sel])) for k in ("cosine","raw_margin","rmse_vs_original")}
            out[suite+"_"+str(group[0])]=part
    return out


def shared():
    from c33_oe import digest
    records=rows("c35/shared")
    assert len(records)==len({r["file"] for r in records})==76
    out={}
    for name,lev,n in [("Microtubules","04",8),("Microtubules","02",44),("CCPs","02",12),("Lysosomes","02",12)]:
        g=[r for r in records if r["file"].startswith(name) and r["file"].endswith(lev+".tif")]
        assert len(g)==n
        values=[]
        for r in g:
            p=AR/"c36/hifi_transfer"/(r["file"]+".json")
            assert digest(p)==r["k_sha"]
            ref=load(p)
            values.append([ref["two"],r["mw"],ref["aniso"],[ref["hifi"]]*3]+
                          ([[r["dart"]]*3] if name!="Lysosomes" else []))
        a=np.array(values)
        out[name+lev]=dict(methods=["two","MW","Aniso","HiFi","DART"][:a.shape[1]],
                           means=a.mean((0,2)).tolist(),aniso_mw=paired(a[:,2]-a[:,1]),
                           aniso_two=paired(a[:,2]-a[:,0]))
    return out


def supplemental():
    r=rows("c38/exchange")
    assert len(r)==24
    out={}
    for name in ("CCPs","Lysosomes"):
        a=np.array([[x[key] for key in ("classic","triad")] for x in r if x["file"].startswith(name)])
        assert a.shape==(12,2,2,3,2)
        out[name]=dict(means=a.mean((0,3)).tolist(),
                       matched=[paired(a[:,j,1]-a[:,j,0]) for j in (0,1)],
                       swap_two=paired(a[:,1,0]-a[:,0,0]),
                       swap_aniso=paired(a[:,0,1]-a[:,1,1]))
    p=load(AR/"c38/pipeline.json")["rows"]
    assert len(p)==8
    out["pipeline"]={k:float(np.median([x[k] for x in p])) for k in ("cpu","gpu","prep_cpu","prep_gpu","rmse")}
    out["pipeline"].update(paired_ratio=float(np.median([x["cpu"]/x["gpu"] for x in p])),
                           max_rmse=max(x["rmse"] for x in p))
    return out


if __name__=="__main__":
    tasks={"c35":c35,"c36":c36,"c37":c37,"c38":c38,"c38/exchange":supplemental,
           "c36/hifi_transfer":hifi_transfer,"c35/shared":shared,"c37/conventions":conventions}
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=list(tasks)+["all"])
    name=parser.parse_args().task
    for key,fn in tasks.items():
        if name not in ("all",key):
            continue
        data=json.dumps(fn(),indent=2,allow_nan=False)
        dest=AR/key/"summary.json" if key!="c37/conventions" else AR/"c37/convention_summary.json"
        if dest.exists():
            assert load(dest)==json.loads(data)
        else:
            with dest.open("x",encoding="utf8") as f:
                f.write(data)
        print(dest)
