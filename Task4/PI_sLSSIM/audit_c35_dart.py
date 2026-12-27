"""C35 transfer diagnostic. Project carrier estimator, third-party frozen networks."""
from review_c34_widths import c, torch, tifffile, np, Path, digest, archive, ARCH, META
from review_c34_frozen import spectrum, corr
from eval_c34_biotisr import ROOT,cosine
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT/"Task5"))
import dart_adapter as dart


def estimate(raw):
    x = c._gentle_equalize_minmax(raw).reshape(3,3,502,502)
    dc = x.mean(1)
    ac = (x*np.exp(-2j*np.pi*np.arange(3)/3)[None,:,None,None]).mean(1)*2
    return c.estimate_triad_carriers_2d(dc,ac,c.build_circular_otf(1004,1004,cutoff_ratio=.21).astype(float))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.22)
    groups = {"CCPs":"CCPs","Factin":"F-actin","Microtubules":"MTs"}
    models = {k:dart.load_dart(v) for k,v in groups.items()}
    test = c.BIOSR4_ROOT/"val"
    jobs = [(test,p.name) for p in sorted((test/"raw").glob("*.tif")) if p.name.split("_")[0] in groups]
    jobs += [(ROOT,r["file"]) for r in META["manifest"] if r["c20"]]
    assert len(jobs)==68
    for folder,name in jobs:
        path = ARCH.parent/"c35/dart"/(name+".json")
        if path.exists():
            assert path.stat().st_size>0
            continue
        raw = tifffile.imread(folder/"raw"/name)
        gt = c.norm_gt_01(tifffile.imread(folder/"gt"/name))
        m,ck = models[name.split("_")[0]]
        triad = estimate(raw)
        x = raw.astype("f")
        x = (x-x.min())/np.ptp(x)
        pred = dart.infer(m,x,triad)
        v = [corr(pred,gt)]+[cosine(a,b) for a,b in zip(spectrum(pred),spectrum(gt))]
        assert np.isfinite(v).all()
        archive(path,dict(file=name,weights=ck.name,sha=digest(ck),code=digest(Path(__file__)),
            adapter=digest(Path(dart.__file__)),scores=v,triad=[[k.tolist(),p,h] for k,p,h in triad]))
        print(name,v,flush=True)
