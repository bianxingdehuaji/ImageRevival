"""Recompute the C46/C47/C49 pilot from derived rows alone (NumPy + stdlib)."""
from pathlib import Path
import csv
import json
import numpy as np

METHODS=("Two","Aniso","Full_MW","MW_no_hf")
SOURCES=("classic","triad","hifi")
PRED=("magnitude","hann","overlap","weighted")


def stat(x):
    x=np.asarray(x,dtype=float)
    assert x.ndim==1 and np.isfinite(x).all()
    ix=np.random.default_rng(42).integers(0,len(x),(10000,len(x)))
    return [float(x.mean()),*np.quantile(x[ix].mean(1),[.025,.975]).tolist()]


def sim_summary(rows):
    groups={}
    for r in rows:
        key=(r["family"],int(r["i"]),int(r["photons"]))
        g=groups.setdefault(key,{})
        assert r["tag"] not in g
        g[r["tag"]]={k:float(v) for k,v in r.items() if k not in ("family","tag")}
    assert len(groups)==72 and all(len(g)==11 for g in groups.values())
    data={}
    controls={}
    for (family,i,ph),g in groups.items():
        base=g["base"]
        for name in ("base","flip","phase"):
            controls.setdefault(name,[]).append(g[name]["cos"])
        target=data.setdefault((family,i),[])
        for tag,r in g.items():
            if tag.startswith(("angle","radial")):
                target.append([base["cos"]-r["cos"],r["dk"],1-r["window"],1-r["overlap"],
                               1-r["overlap"]*r["share"]/base["share"]])
    dev=np.array([v for (fam,i),v in data.items() if fam=="grating"]).reshape(-1,5)
    slopes=(dev[:,1:]*dev[:,:1]).sum(0)/(dev[:,1:]**2).sum(0)
    out=dict(slopes=slopes.tolist(),control={k:float(np.mean(v)) for k,v in controls.items()},
             max_dc=max(float(r["leak"]) for r in rows))
    for group in ("grating","curve","texture","held"):
        v=np.array([v for (fam,i),v in data.items() if (fam!="grating" if group=="held" else fam==group)])
        assert v.shape[1:]==(16,5)
        err=np.abs(v[:,:,1:]*slopes-v[:,:,:1]).mean(1)
        out[group]={k:dict(mae=stat(err[:,j]),difference=stat(err[:,j]-err[:,0])) for j,k in enumerate(PRED)}
        out[group]["zero"]=stat(abs(v[:,:,0]).mean(1))
    return out


def real_summary(rows):
    out={}
    for split,n in [("C20",44),("BioSR_MT",8),("CCPs",12),("Lysosomes",12)]:
        data={}
        for r in rows:
            if r["split"]!=split:
                continue
            z=data.setdefault(r["file"],{})
            key=(r["src"],r["model"],int(r["seed"]))
            assert key not in z
            z[key]=r
        assert len(data)==n
        def mat(z,s):
            return np.asarray([[[float(z[s,m,seed][k]) for k in ("HF15","HF22")] for seed in (42,123,2026)]
                               for m in METHODS])
        arr=np.array([[mat(z,s) for s in SOURCES] for z in data.values()])
        assert arr.shape==(n,3,4,3,2) and np.isfinite(arr).all()
        q=np.array([[float(z[s,"Two",42]["projection"]) for s in SOURCES] for z in data.values()])
        pick=np.argmax(q,axis=1)
        assert all(SOURCES[i]==next(iter(z.values()))["choice"] for i,z in zip(pick,data.values()))
        mean=arr.mean(3)
        result={"choices":np.bincount(pick,minlength=3).tolist()}
        for bi,band in enumerate(("HF15","HF22")):
            d=mean[:,:,:,bi]
            results={}
            for j,m in enumerate(METHODS):
                v=d[:,:,j]
                got=v[np.arange(n),pick]
                best=int(np.argmax(v.mean(0)))
                gap=v-d[:,:,0]
                diff=gap[:,2]-gap[:,0]
                results[m]=dict(fixed=v.mean(0).tolist(),gap=gap.mean(0).tolist(),interaction=stat(diff),
                    pos_neg=int(((gap[:,0]>0)&(gap[:,2]<0)).sum()),
                    neg_pos=int(((gap[:,0]<0)&(gap[:,2]>0)).sum()),
                    by_seed=(arr[:,2,j,:,bi]-arr[:,2,0,:,bi]-arr[:,0,j,:,bi]+arr[:,0,0,:,bi]).mean(0).tolist(),
                    selected=float(got.mean()),vs_hifi=stat(got-v[:,2]),best_fixed=SOURCES[best],
                    vs_best=stat(got-v[:,best]),oracle=float(v.max(1).mean()),wins=int((got==v.max(1)).sum()))
            result[band]=results
        if split=="C20":
            weak=[z for z in data.values() if ("flip","Two",42) in z]
            assert len(weak)==8
            change=np.array([(mat(z,"flip")-mat(z,"hifi")).mean(1) for z in weak])
            result["flip"]={m:stat(change[:,j,0]) for j,m in enumerate(METHODS)}
            delta=change[:,1,0]-change[:,0,0]
            result["flip_gap_delta"]=stat(delta)
            result["flip_all_gap"]=float((mean[:,2,1,0]-mean[:,2,0,0]).mean()+delta.sum()/44)
        out[split]=result
    return out


def compute(root):
    def rows(name):
        with (root/name).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    return dict(sim=sim_summary(rows("simulation.csv")),real=real_summary(rows("real.csv")))


if __name__=="__main__":
    print(json.dumps(compute(Path(__file__).resolve().parent),indent=2,allow_nan=False))
