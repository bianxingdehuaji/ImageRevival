"""Exploratory C20 paired control, separate from the fixed five-row bridge."""
from audit_c44_bridge import OUT,AR,source,load,digest,archive,ROOT,c,torch,tifffile,np,Path,MODES,transform,spectrum,predict,cosine
from report_c44_bridge import stats,save
import sys


@torch.inference_mode()
def replay(j):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    models=[]
    hashes={}
    for rid,seed in zip([168,194,198],[42,123,2026]):
        path=source(rid)[1]
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["seed"]==seed and state["arm"]=="single_w050_retrain"
        m=c.build_model(state["arm"])
        m.load_state_dict(state["model_state_dict"])
        assert all(torch.isfinite(p).all() for p in m.parameters())
        models.append(m.eval().to("cuda",memory_format=torch.channels_last))
        hashes[rid]=digest(path)
    for p in sorted((OUT/"C20").glob("*.json"))[j::3]:
        dest=OUT/"single50"/p.name
        if dest.exists():
            continue
        r=load(p)
        src=AR/"c36/hifi_transfer"/p.name
        assert r["source"]==digest(src)
        k=np.array(load(src)["k"])
        raw=tifffile.imread(ROOT/"raw"/r["file"])
        ref=spectrum(c.norm_gt_01(tifffile.imread(ROOT/"gt"/r["file"])))
        scores={}
        for mode in MODES:
            ft=c.compute_multi_wiener_9ch(transform(raw,mode),known_carriers_cyc_hr=k)
            inp=c.adapt_feature_for_arm("single_w050_retrain",ft)
            scores[mode]=[[cosine(u,v) for u,v in zip(spectrum(predict(m,inp)),ref)] for m in models]
        archive(dest,dict(source=digest(p),code=digest(Path(__file__)),sha=hashes,scores=scores))
        print(p.name)


def report():
    cases=sorted((OUT/"single50").glob("*.json"))
    assert len(cases)==44
    for p in cases:
        r=load(p)
        assert digest(OUT/"C20"/p.name)==r["source"] and r["code"]==digest(Path(__file__))
        assert all(digest(source(int(k))[1])==v for k,v in r["sha"].items())
    def collect(key):
        v={m:np.array([load(p)["scores"][m] if key=="single" else load(OUT/"C20"/p.name)["scores"][m][key] for p in cases]) for m in MODES}
        for m in MODES[1:]:
            v["d_"+m]=v["original"]-v[m]
        return v
    single=collect("single")
    multi=collect("MW_no_hf")
    save("single50.json",dict(single={k:stats(a) for k,a in single.items()},
                               multi_minus_single={k:stats(multi[k]-a) for k,a in single.items()},sha=r["sha"]))


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        replay(int(sys.argv[1]))
