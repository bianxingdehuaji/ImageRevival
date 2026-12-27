"""Follow-up only. Pre-existing 52 MT fields and independent synthetic stress, no C38 fields."""
from audit_c36_carrier import transferred
from audit_c35_estimation import pca_adapter,projected
from review_c34_widths import c,np,torch,ARCH,META,get_model,Path,tifffile,digest,archive,GROUPS
from eval_c34_biotisr import ROOT,predict,cosine
from review_c34_frozen import spectrum,opt,zlib
from scipy.ndimage import gaussian_filter
import json,argparse


def estimate(raw):
    _,ac = projected(raw)
    return np.stack([pca_adapter.rank_one_k(x) for x in ac])


def real():
    models = {i:get_model(i)[1] for j in (1,4) for i in GROUPS[j]}
    cases = sorted((ARCH.parent/"c36").glob("*.tif.json"))
    assert len(cases)==52
    for p in cases:
        prev = json.loads(p.read_text())
        out = ARCH.parent/"c36/rank1"/p.name
        if out.exists():
            continue
        name = prev["file"]
        folder = ROOT if name.endswith("02.tif") else c.BIOSR4_ROOT/"val"
        raw = tifffile.imread(folder/"raw"/name)
        k = estimate(raw)
        ref = spectrum(c.norm_gt_01(tifffile.imread(folder/"gt"/name)))
        def scores(ft,j):
            return [[cosine(x,y) for x,y in zip(spectrum(predict(models[i],ft)),ref)] for i in GROUPS[j]]
        t = scores(transferred(raw,k),1)
        a = scores(c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k),4)
        archive(out,dict(file=name,code=digest(Path(__file__)),rank1_k=k.tolist(),two=t,aniso=a))
        print(name,flush=True)


def synthetic():
    import types
    otf = opt.build_sim_otf(256)
    psf = opt.make_psf_channel(256,256)
    models = {i:get_model(i)[1] for i in GROUPS[4]}
    outputs=[]
    for idx in range(12):
        rng = np.random.default_rng(721900+idx)
        angle = np.deg2rad(rng.uniform(-6,6))
        scale = rng.uniform(.96,1.04)
        ks = opt.CARRIERS_CYC_PER_HR@np.array([[np.cos(angle),-np.sin(angle)],
                                               [np.sin(angle),np.cos(angle)]])*scale
        fn = opt.forward_sim_stack
        flow = types.FunctionType(fn.__code__,dict(fn.__globals__,CARRIERS_CYC_PER_HR=ks),
                                  fn.__name__,fn.__defaults__)
        ph = rng.uniform(0,2*np.pi,3)
        for label,make in [("same",opt.make_same_orient_phase_pair),("off",opt.make_off_axis_pair)]:
            # Targets are kept fixed in microscope coordinates; illumination varies.
            x,y,mask = make(idx,otf)
            for photons in (300,900):
                raw = [flow(o,otf,ph,photons=photons,rng=rng)[0].reshape(9,128,128).astype("f") for o in (x,y)]
                for mode in ("given","blind","rank1"):
                    inputs,errors=[],[]
                    for v in raw:
                        if mode=="given":
                            k=ks
                        elif mode=="rank1":
                            k=estimate(v)
                        else:
                            dc,ac=projected(v)
                            k=np.array([a[0] for a in c.estimate_triad_carriers_2d(dc,ac,otf)])
                        errors.extend((np.linalg.norm(k-ks,axis=1)*256).tolist())
                        feat=c.compute_aniso_diff_wiener_9ch(v,known_carriers_cyc_hr=k)
                        inputs.append(torch.from_numpy(np.concatenate([feat,psf])[None]).cuda())
                    scores=[]
                    for i,m in models.items():
                        with torch.autocast("cuda",dtype=torch.bfloat16):
                            a,b=[m(u)[0,0].float().cpu().numpy().clip(0,1) for u in inputs]
                        sc=opt.fit_free_score(a,b,x,y,mask)
                        scores.append(dict(run=i,**{k:float(v) for k,v in sc.items()}))
                    outputs.append(dict(idx=idx,label=label,photons=photons,mode=mode,truth=ks.tolist(),err=errors,scores=scores))
        print(idx,flush=True)
    archive(ARCH.parent/"c36/shifted.json",dict(rows=outputs,code=digest(Path(__file__)),pca=digest(Path(pca_adapter.__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["real","synthetic"])
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.18)
    with torch.inference_mode():
        (synthetic if p.parse_args().task=="synthetic" else real)()
