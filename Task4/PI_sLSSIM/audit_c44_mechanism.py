"""C44 within-weight interventions. Use private function namespaces only."""
from audit_c44_bridge import (OUT,AR,load,digest,archive,b,c,source,model,predict,spectrum,cosine,
                              np,torch,tifffile,Path,sys,GROUP,opt)
from c38_gpu import projected
import types


def private(fn,**env):
    return types.FunctionType(fn.__code__,dict(fn.__globals__,**env),fn.__name__,fn.__defaults__)


class Capture:
    def __init__(self,swap=None):
        self.swap=swap
        self.rec=None

    def __getattr__(self,k):
        return getattr(np,k)

    def percentile(self,x,q,*args,**kwargs):
        if q==99.95:
            self.rec=x.copy()
        return np.percentile(x,q,*args,**kwargs)

    def clip(self,x,lo,hi,*args,**kwargs):
        v=np.clip(x,lo,hi,*args,**kwargs)
        if lo==.15 and hi==2.5 and np.shape(v)==(3,):
            self.weight=v.copy()
            if self.swap is not None:
                return self.swap.copy()
        return v


def triad(raw,k=None):
    return c.estimate_triad_carriers_2d(*projected(raw),c.build_circular_otf(256,256,cutoff_ratio=.21).astype(float),
                                        known_carriers_cyc_hr=k)


def weights(i,models):
    rng=np.random.default_rng(609400+i)
    d=i%3
    rot=np.deg2rad(rng.uniform(-8,8))
    k=opt.CARRIERS_CYC_PER_HR@np.array([[np.cos(rot),-np.sin(rot)],[np.sin(rot),np.cos(rot)]])*rng.uniform(.94,1.06)
    src=AR/"c40/pairs"/f"{i:02}.json"
    old=load(src)
    assert np.array_equal(k,old["truth"])
    flow=private(opt.forward_sim_stack,CARRIERS_CYC_PER_HR=k)
    otf=opt.build_sim_otf(256)
    ph=rng.uniform(0,2*np.pi,3)
    theta=np.arctan2(*k[d])+np.deg2rad(rng.uniform(-22,22))
    freq=rng.uniform(.242,.279)
    yy,xx=np.indices((256,256))-128
    rr=yy**2+xx**2
    wave=.45*np.exp(-rr/(2*rng.uniform(35,58)**2))*np.cos(
        2*np.pi*freq*(yy*np.sin(theta)+xx*np.cos(theta))+rng.uniform(0,2*np.pi))
    x,y=opt.match_dc_pair(.5+wave,.5-wave,otf)
    rows={}
    for photons in (300,900):
        pairs=[]
        pred={key:[] for key in ["target","given","given_target_weights","target_given_weights"]}
        for obj in (x,y):
            raw=flow(obj,otf,ph,photons=photons,rng=rng)[0].reshape(9,128,128).astype("f")
            target=np.array([v[0] for v in triad(raw)])
            target[d]=k[d]
            controls=dict(target=target,given=k)
            values={}
            for mode,ks in controls.items():
                h=np.maximum([v[2] for v in triad(raw,ks)],1e-3)
                w=np.clip(h**2/(np.mean(h**2)+1e-8),.15,2.5)
                values[mode]=dict(coh=h.tolist(),w=w.tolist(),share=float(w[d]/w.sum()),
                                  before=float(h[d]**2/(h**2).sum()),other=float(np.delete(h,d).mean()))
            pairs.append(values)
            for mode in pred:
                keys=mode.split("_")
                probe=Capture(None if len(keys)==1 else np.array(values[keys[1]]["w"]))
                f=private(c.compute_aniso_diff_wiener_9ch,np=probe)(raw,known_carriers_cyc_hr=controls[keys[0]])
                assert np.allclose(probe.weight,values[keys[0]]["w"])
                pred[mode].append([predict(m,f) for m in models])
        scores={mode:[opt.fit_free_score(a,bp,x,y,rr<=3600) for a,bp in zip(*v)] for mode,v in pred.items()}
        for mode in controls:
            ref=next(r for r in old["rows"] if r["mode"]==mode and r["photons"]==photons)
            assert max(abs(a["cosine"]-z["cosine"]) for a,z in zip(ref["scores"],scores[mode]))<.02
            assert [s["run"] for s in ref["scores"]]==GROUP["Aniso"]
        rows[str(photons)]=dict(pairs=pairs,scores=scores)
    return dict(idx=i,axis=d,source=digest(src),rows=rows)


def two(raw,k=None):
    probe=Capture()
    carriers=[]
    def estimate(dc,ac,init,otf,**kw):
        z=b._blind_estimate_direction(dc,ac,init if k is None else k[len(carriers)],otf,refine_carrier=k is None)
        carriers.append(z[0])
        return z
    f=private(b.sim_demod_generic,np=probe,_blind_estimate_direction=estimate)(raw)
    assert np.allclose(f,scale(probe.rec,"p"))
    return f,probe.rec,np.array(carriers)


def scale(x,key):
    if key=="p":
        return np.clip(x/np.percentile(x,99.95),0,1).astype("f")
    return ((x-x.min())/(np.ptp(x)+1e-8)).astype("f")


def stats(x,u):
    ratio=(np.percentile(u,99.95)-u.min())/np.ptp(u)
    return [float(v) for v in (x.mean(),x.std(),np.percentile(x,99),x.max(),1-ratio,
                               (x>=1).mean(),np.percentile(u,99.95)/u.max(),u.min()/u.max())]


def stress(p,models):
    raw=tifffile.imread(p)
    gt=c.norm_gt_01(tifffile.imread(p.parent.parent/"gt"/p.name))
    ref=spectrum(gt)
    t,u,k=two(raw)
    ks=[]
    def track(*args,**kwargs):
        v=c.estimate_triad_carriers_2d(*args,**kwargs)
        ks.extend(a[0] for a in v)
        return v
    mw=private(c.compute_multi_wiener_9ch,estimate_triad_carriers_2d=track)(raw)
    ks=np.array(ks)
    inputs={"Two":stats(t,u)}
    for i,name in enumerate(["05","18","50"]):
        inputs[name]=stats(mw[3+i],mw[3+i])
    def score(m,f):
        pred=predict(m,f)
        return [float(c.compute_psnr_ssim(pred,gt)[0]),float(cosine(spectrum(pred)[1],ref[1]))]
    scores={}
    for carrier in ("triad","prior"):
        v=two(raw,ks)[1] if carrier=="triad" else u
        ft=mw if carrier=="triad" else c.compute_multi_wiener_9ch(raw,known_carriers_cyc_hr=k)
        for norm in ("minmax","p"):
            t9=np.repeat(scale(v,norm)[None],9,0)
            f9=c.adapt_feature_for_arm("mw_no_hf_retrain",ft)
            f9[3:6]=scale(ft[4],norm)
            scores[carrier+"_"+norm]=[[score(m,f) for m in group] for group,f in zip(models,[t9,f9])]
    return dict(file=p.name,inputs=inputs,scores=scores,prior=k.tolist(),triad=ks.tolist(),
                displacement=(np.linalg.norm(k-ks,axis=1)*gt.shape[0]).tolist())


@torch.inference_mode()
def main(task):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    runs=[214,216,218]
    if task=="weights":
        models=[model(i) for i in GROUP["Aniso"]]
        jobs=range(60)
    else:
        assert task=="stress"
        models=[[model(i) for i in GROUP["Two"]],[]]
        for rid,seed in zip(runs,[42,123,2026]):
            path=source(rid)[1]
            r=load(AR/"c39"/f"c39_single_w018_retrain_s{seed}.json")
            assert r["run_id"]==rid and digest(path)==r["sha256"]
            m=c.build_model("mw_no_hf_retrain")
            m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model_state_dict"])
            models[1].append(m.eval().to("cuda",memory_format=torch.channels_last))
        jobs=sorted((c.STRESS_ROOT/"snr_very_low/raw").glob("*.tif"))
    for i,p in enumerate(jobs):
        dest=OUT/("probe_"+task)/f"{i:02}.json"
        if dest.exists():
            assert load(dest)["code"]==digest(Path(__file__))
            continue
        record=(weights if task=="weights" else stress)(p,models)
        archive(dest,dict(code=digest(Path(__file__)),**record))
        print(i,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
