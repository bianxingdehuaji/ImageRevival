"""Frozen kernel inventory and exploratory family sensitivity. Stdout only."""
from pathlib import Path
import json
import numpy as np
from ie_hi0_replay import ARC, HERE, fingerprint, manifest, read, resample, check, summary


def inventory():
    p = ARC/"probecontrol01"
    pr = read(p/"protocol.json")
    assert fingerprint(HERE/"ie_probe_control.py")==pr["script"]
    rows = read(p/"probes.json")
    for batch, script, key in [("probesingle02","single","script"),("contextl2301","l23","code")]:
        spec = read(ARC/batch/"protocol.json")
        assert spec["probe"]==fingerprint(p/"probes.json")
        assert spec[key]==fingerprint(HERE/f"ie_{script}.py")
    for name in ("probe","axis_dev","trace","internal","cancel","hold","search","search_origin",
                 "bg_transfer","bg_factor","distance","e_noise","rank","e_factor"):
        fingerprint(HERE/f"ie_{name}.py")
    for name in ("audit_c54_response","run_c32_suite","run_c27_biosr4"):
        fingerprint(HERE/f"{name}.py")
    out = {}
    for rid in (138,173):
        out[rid] = {}
        for stage,dim in dict(rg5=64,linear=64,relu=64,out9=81,front9=81,pre9=81).items():
            sub = [v for v in rows if v["run"]==rid and v["stage"]==stage]
            assert sorted(v["index"] for v in sub)==list(range(36))
            folded = [v for v in sub if v["weights"] is not None]
            assert [v["index"] for v in folded]==[0,12,24]
            w = np.array([v["weights"] for v in folded])
            assert w.shape==(3,dim) and np.isfinite(w).all()
            out[rid][stage] = dict(shape=list(w.shape),mean_norm=float(np.linalg.norm(w.mean(0))),
                                   scales=[v["scale"] for v in folded])
    return out


def sensitivity(b,rid,old):
    f = b=="F"
    n,r = (256,3) if f else (192,1)
    rows = [v["runs"][rid] for i in range(0,n,8) for v in read(ARC/f"context{b.lower()}01/1_{i}.json")]
    z = np.array(rows if f else [v["z"] for v in rows]).reshape(n,r,2,2,-1)
    # Independent binary searches for wins including half ties.
    k = np.zeros((n,n))
    for m,sign in [(7,1),(1,-1)] if f else [(1,1),(0,-1)]:
        for d in (0,1):
            for j,neg in enumerate(z[:,:,0,d,m]):
                for side in ("left","right"):
                    wins = np.searchsorted(np.sort(neg),z[:,:,1,d,m],side=side)
                    k[:,j] += sign*(-1)**d*wins.sum(1)/(2*r*r)
    idx = resample(np.random.default_rng(old["seed"]),n)
    w = np.zeros((10000,n))
    np.add.at(w,(np.arange(len(w))[:,None],idx),1/n)
    scores = ((w@k)*w).sum(1)
    check(summary(k.mean(),scores),old["models"][rid]["contrasts"]["native-physical"]["all"])
    result = dict(bonf3=np.quantile(scores,[.025/3,1-.025/3]).tolist(),omit=[])
    for i in range(4):
        keep = np.arange(n)//2%4!=i
        v = w[:,keep]*4/3
        sub = k[keep][:,keep]
        result["omit"].append(summary(sub.mean(),((v@sub)*v).sum(1)))
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Checks require normal Python mode")
    fingerprint(Path(__file__).resolve())
    old = read(ARC/"contexthi001/results.json")["results"]
    result = {b+rid:sensitivity(b,rid,old[b]) for b in old for rid in old[b]["models"]}
    print(json.dumps(dict(kernels=inventory(),sensitivity=result,sha256=manifest),indent=2,allow_nan=False))
