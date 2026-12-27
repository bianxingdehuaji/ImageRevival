"""Frozen phase-order intervention in real microscopy, holding carrier estimation fixed."""
from audit_c36_hifi import c,np,torch,ARCH,get_model,Path,tifffile,digest,archive,GROUPS,ROOT,EXTRA,predict,cosine,spectrum,json
from audit_c36_carrier import transferred
import sys
METHOD=sys.argv[1]
assert METHOD in ("two","mw")
from report_c34_review import paired,load
FOLDER=ARCH.parent/"c42"/METHOD
MODES=("original","cycle","reverse","compensate","dc")


def report():
    result={}
    records=[load(p) for p in sorted((FOLDER/"fields").glob("*.json"))]
    assert len({r["file"] for r in records})==len(records)==76
    for name,lev,n in [("Microtubules","04",8),("Microtubules","02",44),("CCPs","02",12),("Lysosomes","02",12)]:
        group=[r for r in records if r["file"].startswith(name) and r["file"].endswith(lev+".tif")]
        v=np.array([[r["scores"][mode] for mode in MODES] for r in group])
        assert v.shape==(n,5,3,2)
        out=dict(means=v.mean((0,2)).tolist(),replay_error=max(r["diff"] for r in group))
        for i,k in enumerate(MODES[1:],1):
            out["original_minus_"+k]=paired(v[:,0]-v[:,i])
        result[name+lev]=out
    path=FOLDER/"summary.json"
    if path.exists():
        assert load(path)==result
    else:
        archive(path,result)


@torch.inference_mode()
def main():
    models=[get_model(i)[1] for i in GROUPS[1 if METHOD=="two" else 3]]
    for p in sorted((ARCH.parent/"c36/hifi_transfer").glob("*.tif.json")):
        out=FOLDER/"fields"/p.name
        if out.exists():
            continue
        r=load(p)
        name=r["file"]
        folder=c.BIOSR4_ROOT/"val" if name.endswith("04.tif") else ROOT if name.startswith("Microtubules") else EXTRA
        raw=tifffile.imread(folder/"raw"/name)
        stack=raw.reshape(3,3,*raw.shape[-2:])
        ref=spectrum(c.norm_gt_01(tifffile.imread(folder/"gt"/name)))
        k=np.array(r["k"])
        scores={}
        for mode,order in zip(MODES,([0,1,2],[1,2,0],[0,2,1],[0,2,1],None)):
            x=stack[:,order] if order else np.repeat(stack.mean(1,keepdims=True),3,axis=1)
            carrier=-k if mode=="compensate" else k
            ft=(transferred(x.reshape(raw.shape),carrier) if METHOD=="two" else
                c.compute_multi_wiener_9ch(x.reshape(raw.shape),known_carriers_cyc_hr=carrier))
            scores[mode]=[[cosine(u,v) for u,v in zip(spectrum(predict(m,ft)),ref)] for m in models]
        prev=r["two"] if METHOD=="two" else load(ARCH.parent/"c35/shared"/p.name)["mw"]
        diff=float(np.max(np.abs(np.array(scores["original"])-prev)))
        assert diff<.001
        archive(out,dict(file=name,source=digest(p),code=digest(Path(__file__)),scores=scores,diff=diff))
        print(name,flush=True)
    report()


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.18)
    main()
