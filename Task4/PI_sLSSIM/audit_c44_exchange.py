"""Post hoc three-factor frozen input/back-end exchange at fixed native scaling."""
from audit_c44_bridge import (OUT,AR,source,load,digest,archive,c,predict,spectrum,cosine,
                              np,torch,tifffile,Path,GROUP,model)
from audit_c44_mechanism import two
from report_c44_bridge import stats,save
import itertools

BACKENDS={"Two":GROUP["Two"],"single18":[214,216,218],"MW_no_hf":GROUP["MW_no_hf"]}


def load_models():
    result={}
    for label,ids in BACKENDS.items():
        result[label]=[]
        for rid,seed in zip(ids,[42,123,2026]):
            path=source(rid)[1]
            if label=="single18":
                ref=load(AR/"c39"/f"c39_single_w018_retrain_s{seed}.json")
                assert ref["run_id"]==rid and ref["sha256"]==digest(path)
                m=c.build_model("mw_no_hf_retrain")
                m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["model_state_dict"])
                m=m.eval().to("cuda",memory_format=torch.channels_last)
            else:
                assert digest(path)==load(OUT/"manifest.json")["models"][str(rid)]["sha"]
                m=model(rid)
            result[label].append(m)
    return result


def probe(r,models):
    folder=c.STRESS_ROOT/"snr_very_low"
    raw=tifffile.imread(folder/"raw"/r["file"])
    gt=c.norm_gt_01(tifffile.imread(folder/"gt"/r["file"]))
    hf=spectrum(gt)[1]
    def score(m,x):
        p=predict(m,x)
        return [float(c.compute_psnr_ssim(p,gt)[0]),float(cosine(spectrum(p)[1],hf))]
    scores={}
    for k in ("triad","prior"):
        carrier=np.array(r[k])
        two_input=np.repeat(two(raw,carrier)[0][None],9,0)
        multi=c.adapt_feature_for_arm("mw_no_hf_retrain",c.compute_multi_wiener_9ch(raw,known_carriers_cyc_hr=carrier))
        single=multi.copy()
        single[3:6]=multi[4]
        scores[k]={}
        for name,f in zip(BACKENDS,[two_input,single,multi]):
            scores[k][name]={label:[score(m,f) for m in ms] for label,ms in models.items()
                             if "Two" in (name,label) or name==label}
    return dict(file=r["file"],scores=scores)


def report():
    rows=[load(p) for p in sorted((OUT/"exchange").glob("*.json"))]
    assert len({r["file"] for r in rows})==len(rows)==16
    assert all(r["code"]==digest(Path(__file__)) for r in rows)
    result={}
    for start in ("single18","MW_no_hf"):
        cube={}
        for i,j,k in itertools.product(range(2),repeat=3):
            cube[i,j,k]=np.array([r["scores"][("triad","prior")[i]][("Two" if j else start)][("Two" if k else start)] for r in rows])
        effects={}
        for d,name in enumerate(("carrier","input","backend")):
            parts=[]
            for order in itertools.permutations(range(3)):
                orig=tuple(int(order.index(u)<order.index(d)) for u in range(3))
                end=tuple(int(v or u==d) for u,v in enumerate(orig))
                parts.append(cube[end]-cube[orig])
            effects[name]=np.mean(parts,axis=0)
        gap=cube[1,1,1]-cube[0,0,0]
        assert np.allclose(sum(effects.values()),gap)
        primary=np.array([[r["scores"]["original"][k] for k in ("Two","MW_no_hf")]
                            for r in [load(OUT/"stress"/(z["file"]+".json")) for z in rows]])
        assert np.max(abs(cube[1,1,1]-primary[:,0][:,:,[0,4]]))<.002
        if start=="MW_no_hf":
            assert np.max(abs(cube[0,0,0]-primary[:,1][:,:,[0,4]]))<.002
        else:
            assert np.max(abs(cube[0,0,0]-np.array([load(p)["scores"]["triad_minmax"][1] for p in sorted((OUT/"probe_stress").glob("*.json"))])))<.002
        effects.update(gap=gap,carrier_on_source=cube[1,0,0]-cube[0,0,0],carrier_on_two=cube[1,1,1]-cube[0,1,1],
                       matched_prior_gap=cube[1,1,1]-cube[1,0,0],matched_triad_gap=cube[0,1,1]-cube[0,0,0])
        result[start]=dict(effects={k:stats(v) for k,v in effects.items()},
                           cells={"".join(map(str,k)):stats(v) for k,v in cube.items()})
    save("exchange.json",result)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    models=load_models()
    for p in sorted((OUT/"probe_stress").glob("*.json")):
        dest=OUT/"exchange"/p.name
        if not dest.exists():
            archive(dest,dict(code=digest(Path(__file__)),source=digest(p),**probe(load(p),models)))
            print(p.name)
    report()


if __name__=="__main__":
    main()
