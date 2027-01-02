"""Paired field bootstrap of the frozen C52 2 x 3 design."""
from pathlib import Path
import json
import hashlib
import numpy as np

PROJECT_ROOT=Path(__file__).resolve().parents[2]
AR=PROJECT_ROOT/"output/Task4/PI_sLSSIM/archive_records"
D=AR/"c52_cross"
SOURCES=("classic","triad","hifi")


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stats(x):
    # fields x seeds x metrics
    m=x.mean(1)
    draws=np.random.default_rng(42).integers(len(m),size=(10000,len(m)))
    ci=np.quantile(m[draws].mean(1),[.025,.975],axis=0)
    return dict(mean=m.mean(0).tolist(),ci=ci.T.tolist(),seeds=x.mean(0).tolist(),
                wins=(m>0).sum(0).tolist())


def main():
    manifest=load(AR/"c50_classic_aniso/three_seed_summary.json")
    files=sorted((D/"fields").glob("*.json"))
    assert len(files)==34 and [p.name for p in files]==[n+".json" for n in manifest["names"][0]]
    data=[]
    errors=[]
    for p in files:
        row=load(p)
        assert row["file"]+".json"==p.name
        assert row["code"]==sha(Path(__file__).with_name("audit_c52_cross.py"))
        assert sha(AR/"c35/hifi"/p.name)==row["params"]
        ref=load(AR/"c44_oe_bridge/val"/p.name)
        assert all(row[k]==ref[k] for k in ("raw","gt"))
        x=np.array([row["scores"][s] for s in SOURCES])
        assert x.shape==(3,2,3,4) and np.isfinite(x).all()
        data.append(x)
        old=np.array(ref["scores"]["original"]["Aniso"])[:,0]
        base=AR/"c50_classic_aniso"
        new=np.array([load(f/"validation"/p.name)["psnr"] for f in [base,base/"s123",base/"s2026"]])
        errors.append([x[1,0,:,0]-old,x[0,1,:,0]-new])
    z=np.stack(data)
    old,new=z[:,:,0],z[:,:,1]
    train=new-old
    carrier=z[:,0]-z[:,1]
    native=new[:,0]-old[:,1]
    a=train[:,:2].mean(1)
    b=carrier.mean(1)
    np.testing.assert_allclose(native,a+b,atol=1e-10)
    contrasts={s+"_train":train[:,i] for i,s in enumerate(SOURCES)}
    contrasts.update(old_swap=carrier[:,0],new_swap=carrier[:,1],interaction=train[:,0]-train[:,1],
                     native=native,training_average=a,inference_average=b)
    results=dict(runs=[[173,195,197],[219,221,220]],seeds=[42,123,2026],metrics=["PSNR","SSIM","HF15","HF22"],
                 code=sha(Path(__file__)),fields={p.name:sha(p) for p in files},
                 means={s:z[:,i].mean((0,2)).tolist() for i,s in enumerate(SOURCES)},
                 contrasts={k:stats(v) for k,v in contrasts.items()},
                 replay_psnr_mean_delta=np.mean(errors,(0,2)).tolist(),
                 replay_psnr_max_abs=np.abs(errors).max((0,2)).tolist(),
                 bootstrap=dict(unit="field",n=10000,seed=42))
    for s in ("CCPs","ER","Factin","Microtubules"):
        idx=[i for i,p in enumerate(files) if p.name.startswith(s+"_")]
        results[s]=dict(n=len(idx),means={k:v[idx].mean((0,1)).tolist() for k,v in contrasts.items()})
    out=D/"summary.json"
    if out.exists():
        assert results==load(out)
    else:
        out.write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")
    print("Means",results["means"])
    for k,r in results["contrasts"].items():
        print(k, np.round([r["mean"][0],*r["ci"][0],*np.array(r["seeds"])[:,0]],6),r["wins"][0])
    print("PSNR replay mean and max",results["replay_psnr_mean_delta"],results["replay_psnr_max_abs"])


if __name__=="__main__":
    main()
