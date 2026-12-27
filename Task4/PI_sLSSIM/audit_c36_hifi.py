"""Post hoc transfer of the HiFi-fork carrier axis/radius to two frozen pipelines."""
from audit_c36_carrier import transferred
from review_c34_widths import c,np,torch,ARCH,get_model,Path,tifffile,digest,archive,GROUPS
from eval_c34_biotisr import ROOT,predict,cosine
from review_c34_frozen import spectrum
from c38_gpu import projected
from scipy.ndimage import gaussian_filter
from Task4.prepare_c38_external import ROOT as EXTRA
import json


def disambiguate(raw,params):
    # MATLAB stores atan(py/px) rather than atan2. Resolve sign with only measured AC and high-pass DC.
    dc,ac=projected(raw)
    n=dc.shape[-1]
    window=np.outer(np.hanning(n),np.hanning(n))
    t=np.arange(n)
    ks,peaks=[],[]
    for d,(angle,r,*_) in enumerate(params):
        theta=np.deg2rad(angle)
        k=r*np.array([np.sin(theta),np.cos(theta)])/(2*n)
        ramp=np.exp(-4j*np.pi*(k[0]*t[:,None]+k[1]*t))
        prod=(dc[d]-gaussian_filter(dc[d],4))*ac[d]*window
        values=[float(abs((prod*m).sum())) for m in [ramp,ramp.conj()]]
        ks.append(k if values[0]>=values[1] else -k)
        peaks.append(values)
    return np.array(ks),peaks


def main():
    models={i:get_model(i)[1] for j in (1,4) for i in GROUPS[j]}
    cases=sorted((ARCH.parent/"c35/hifi").glob("Microtubules*.json"))+sorted((ARCH.parent/"c38/hifi").glob("*.json"))
    assert len(cases)==76
    for p in cases:
        src=json.loads(p.read_text())
        out=ARCH.parent/"c36/hifi_transfer"/p.name
        if out.exists():
            continue
        name=src["file"]
        folder=c.BIOSR4_ROOT/"val" if name.endswith("04.tif") else ROOT if name.startswith("Microtubules") else EXTRA
        raw=tifffile.imread(folder/"raw"/name)
        k,sign=disambiguate(raw,src["params"])
        gt=c.norm_gt_01(tifffile.imread(folder/"gt"/name))
        ref=spectrum(gt)
        def scores(ft,j):
            return [[cosine(x,y) for x,y in zip(spectrum(predict(models[i],ft)),ref)] for i in GROUPS[j]]
        t=scores(transferred(raw,k),1)
        a=scores(c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k),4)
        archive(out,dict(file=name,code=digest(Path(__file__)),k=k.tolist(),sign_peaks=sign,
                         two=t,aniso=a,hifi=src["scores"][1:]))
        print(name,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.18)
    main()
