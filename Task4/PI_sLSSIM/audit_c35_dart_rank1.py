"""Sensitivity of the DART adapter to the project rank-one carrier estimate."""
from audit_c35_dart import dart,c,np,torch,ARCH,ROOT,digest,Path,archive,tifffile,spectrum,corr,cosine
from audit_c36_rank1 import estimate,projected
import json


def main():
    m,ck = dart.load_dart("MTs")
    files=sorted((ARCH.parent/"c35/dart").glob("Microtubules*.json"))
    assert len(files)==52
    for path in files:
        name=json.loads(path.read_text())["file"]
        out=ARCH.parent/"c35/dart_rank1"/path.name
        if out.exists():
            continue
        folder=ROOT if name.endswith("02.tif") else c.BIOSR4_ROOT/"val"
        raw=tifffile.imread(folder/"raw"/name)
        dc,ac=projected(raw)
        triad=c.estimate_triad_carriers_2d(dc,ac,c.build_circular_otf(1004,1004,cutoff_ratio=.21).astype(float),
                                          known_carriers_cyc_hr=estimate(raw))
        gt=c.norm_gt_01(tifffile.imread(folder/"gt"/name))
        x=raw.astype("f")
        pred=dart.infer(m,(x-x.min())/np.ptp(x),triad)
        v=[corr(pred,gt)]+[cosine(a,b) for a,b in zip(spectrum(pred),spectrum(gt))]
        assert np.isfinite(v).all()
        archive(out,dict(file=name,sha=digest(ck),code=digest(Path(__file__)),
                         scores=v,triad=[[k.tolist(),p,h] for k,p,h in triad]))
        print(name,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.2)
    main()
