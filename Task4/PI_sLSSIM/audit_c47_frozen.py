"""C47/49 frozen carrier-source pilot. All writes confined to new diagnostics."""
from audit_c44_bridge import (AR,OUT,DB,load,digest,fields,init,archive,np,torch,
                              c,predict,spectrum,cosine,tifffile,transferred,Path)
from c38_gpu import projected
from scipy.ndimage import gaussian_filter
import sys

DEST=AR/"c46_49_pilot"
KEYS=["Two","Aniso","Full_MW","MW_no_hf"]


def projection(raw,k):
    dc,ac=projected(raw)
    n=dc.shape[-1]
    w=np.hanning(n)
    t=np.arange(n)
    z=(dc-gaussian_filter(dc,(0.,4.,4.)))*ac*np.outer(w,w)
    return [float(abs((u*np.exp(-4j*np.pi*(ky*t[:,None]+kx*t))).sum())/
                  (np.abs(u).sum()+1e-15)) for u,(ky,kx) in zip(z,k)]


def sources(split,p):
    h=load(p)
    ks={"hifi":h["k"]}
    if split in ("C20","BioSR_MT"):
        cl=load(AR/"c36/reverse"/p.name)
        tr=load(AR/"c36"/p.name)["half"]
        ks.update(classic=cl["classic_k"],triad=tr["k"])
        old={s:{m:x[m.lower()] for m in KEYS[:2]} for s,x in [("classic",cl),("triad",tr)]}
        peaks=np.array(h["sign_peaks"])
        weak=np.where(peaks.max(1)/peaks.min(1)<1.1)[0].tolist() if split=="C20" else []
    else:
        ex=load(AR/"c38/exchange"/p.name)
        ks.update(classic=ex["classic_k"],triad=ex["triad_k"])
        old={s:dict(zip(KEYS[:2],ex[s])) for s in ("classic","triad")}
        weak=[]
    return ks,old,weak


@torch.inference_mode()
def main(shard,total):
    assert digest(DB)==load(OUT/"manifest.json")["db"]
    models=init()
    jobs=[x for x in fields() if x[3] is not None]
    assert len(jobs)==76
    jobs.sort(key=lambda x:(not sources(x[0],x[3])[2],x[0]!="C20",x[2]))
    for split,folder,name,p in jobs[shard::total]:
        path=DEST/"real"/p.name
        if path.exists():
            assert load(path)["code"]==digest(Path(__file__))
            continue
        ks,scores,weak=sources(split,p)
        refrow=load(OUT/split/p.name)
        assert refrow["raw"]==digest(folder/"raw"/name) and refrow["gt"]==digest(folder/"gt"/name)
        assert refrow["source"]==digest(p)
        raw=tifffile.imread(folder/"raw"/name)
        q={s:projection(raw,np.array(k)) for s,k in ks.items()}
        choice=max(q,key=lambda s:np.mean(q[s]))
        ref=spectrum(c.norm_gt_01(tifffile.imread(folder/"gt"/name)))
        scores["hifi"]={m:refrow["scores"]["original"][m] for m in KEYS}
        if weak:
            assert len(weak)==1
            k=np.array(ks["hifi"])
            k[weak]*=-1
            ks["flip"]=k.tolist()
            scores["flip"]={}
        for s in list(scores):
            if s=="hifi":
                continue
            k=np.array(ks[s])
            mw=c.compute_multi_wiener_9ch(raw,known_carriers_cyc_hr=k)
            feats={"Full_MW":mw,"MW_no_hf":c.adapt_feature_for_arm("mw_no_hf_retrain",mw)}
            if s=="flip":
                feats.update(Two=transferred(raw,k),Aniso=c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k))
            for m,ft in feats.items():
                scores[s][m]=[[float(cosine(x,y)) for x,y in zip(spectrum(predict(net,ft)),ref)] for net in models[m]]
        archive(path,dict(split=split,file=name,k=ks,choice=choice,projection=q,scores=scores,
                          weak=weak,code=digest(Path(__file__)),source=digest(OUT/split/p.name)))
        print(split,name,flush=True)


if __name__=="__main__":
    main(*map(int,sys.argv[1:]))
