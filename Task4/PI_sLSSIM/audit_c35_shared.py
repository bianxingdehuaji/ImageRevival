"""Common HiFi-derived k for C31 and the DART adapter. No model selection."""
from audit_c35_dart import dart,c,np,torch,ARCH,ROOT,digest,Path,archive,tifffile,spectrum,corr,cosine
from Task4.prepare_c38_external import ROOT as EXTRA
from c38_gpu import projected
from review_c34_widths import get_model,GROUPS
from eval_c34_biotisr import predict
import json


def main():
    models={i:get_model(i)[1] for i in GROUPS[3]}
    darts={n:dart.load_dart(n) for n in ("MTs","CCPs")}
    paths=sorted((ARCH.parent/"c36/hifi_transfer").glob("*.tif.json"))
    assert len(paths)==76
    for p in paths:
        out=ARCH.parent/"c35/shared"/p.name
        if out.exists():
            continue
        ref=json.loads(p.read_text())
        name=ref["file"]
        folder=c.BIOSR4_ROOT/"val" if name.endswith("04.tif") else ROOT if name.startswith("Microtubules") else EXTRA
        raw=tifffile.imread(folder/"raw"/name)
        gt=c.norm_gt_01(tifffile.imread(folder/"gt"/name))
        k=np.array(ref["k"])
        target=spectrum(gt)
        def scores(x):
            return [cosine(u,v) for u,v in zip(spectrum(x),target)]
        ft=c.compute_multi_wiener_9ch(raw,known_carriers_cyc_hr=k)
        mw=[scores(predict(m,ft)) for m in models.values()]
        d=None
        if not name.startswith("Lysosomes"):
            m,_=darts["CCPs" if name.startswith("CCPs") else "MTs"]
            dc,ac=projected(raw)
            triad=c.estimate_triad_carriers_2d(dc,ac,c.build_circular_otf(1004,1004,cutoff_ratio=.21).astype(float),
                                              known_carriers_cyc_hr=k)
            x=raw.astype("f")
            d=scores(dart.infer(m,(x-x.min())/np.ptp(x),triad))
        archive(out,dict(file=name,code=digest(Path(__file__)),mw=mw,dart=d,k_sha=digest(p)))
        print(name,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.22)
    main()
