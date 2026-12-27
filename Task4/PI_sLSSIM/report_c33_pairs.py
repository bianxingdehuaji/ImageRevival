"""Seed-matched contrasts for the C33 queue. Never pool fields across seeds."""
import json
import numpy as np
from c33_oe import ARCH, save


def get(arm,seed):
    path = ARCH / f"c33_{arm}_s{seed}.json"
    if seed==42 and arm!="multi_wiener":
        name = f"c32_{arm}_s42.json"
        path = ARCH.parents[1]/"c32_results"/name
        if not path.exists():
            path = next(ARCH.parent.rglob(name))
    result = json.loads(path.read_text(encoding="utf8"))
    assert result["arm"]==arm and result["seed"]==seed
    return result


def rows(result,split):
    if split=="val":
        return result["biosr4_val_rows"]
    if split=="external":
        return [r for r in result["biotisr_rows"] if r["split"]=="holdout44"]
    return result["val_stress_rows"][split]


def contrast(left,right,seeds):
    pairs = [(get(left,s), get(right,s)) for s in seeds]
    out = dict(ids=[[a["run_id"],b["run_id"]] for a,b in pairs],seeds=seeds)
    for a,b in pairs:
        if "dc_gt_sha256" in a and "dc_gt_sha256" in b:
            assert a["dc_gt_sha256"]==b["dc_gt_sha256"]
    for split in ("val","snr_low","snr_very_low","mie_scattering","zernike_aberration","external"):
        for key in ("psnr","ssim"):
            deltas = []
            fields = None
            for a,b in pairs:
                x,y = [{r["file"]:r[key] for r in rows(m,split)} for m in (a,b)]
                fields = fields or sorted(x)
                assert sorted(x)==sorted(y)==fields
                assert len(fields)=={"val":34,"external":44}.get(split,16)
                deltas.append([x[f]-y[f] for f in fields])
            v = np.mean(deltas,axis=0)
            boot = np.random.default_rng(42).choice(v,(10000,len(v))).mean(1)
            out[split+"_"+key] = dict(seed_means=np.mean(deltas,axis=1).tolist(),
                    mean=float(v.mean()),wins=int((v>0).sum()),n=len(v),
                    ci95=np.quantile(boot,[.025,.975]).tolist())
    return out


def report():
    for label,left,right in [("mw_vs_single","mw_no_hf_retrain","single_w050_retrain"),
                             ("static_vs_dynamic","mw_static_ca","multi_wiener"),
                             ("nohf_vs_dynamic","mw_no_hf_retrain","multi_wiener")]:
        try:
            out = dict(all_seeds=contrast(left,right,[42,123,2026]),
                       additional_seeds=contrast(left,right,[123,2026]))
        except (FileNotFoundError,StopIteration):
            continue
        save(ARCH/(label+".json"),out)


if __name__=="__main__":
    report()
