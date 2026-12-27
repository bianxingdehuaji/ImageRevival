"""Aggregate fixed C34 diagnostics with field-level paired uncertainty."""
from report_c34_review import load, ARCH as PREV, np, paired, summary
import json

ROOT = PREV.parent/"c34_evidence"
META = load(PREV/"external.json")
IDS = META["runs"]
C33 = ROOT.parent/"c33"


def biosr():
    rows = [load(p) for p in sorted((ROOT/"biosr").glob("*.json"))]
    files = [r["file"] for r in rows]
    assert len(set(files))==len(files)==34
    metrics = ["psnr","ssim","rse","rsp","sr_frc"]
    def data(rid):
        if rid in IDS[3]+IDS[4]:
            new = [r["runs"][str(rid)] for r in rows]
            assert all(r["sha"]==META["sha"][str(rid)][1] for r in new)
            fresh = np.array([[r[k] for k in metrics] for r in new])
            if rid in IDS[4]:
                return fresh
        old = load(C33/f"c33_optical_r{rid}.json")
        assert old["sha256"]==META["sha"][str(rid)][1]
        by_name = {r["file"]:r for r in old["biosr4_val_rows"]}
        assert sorted(by_name)==files
        vals = np.array([[by_name[f][k] for k in metrics] for f in files])
        if rid in IDS[3]:
            assert np.allclose(fresh,vals,atol=1e-5,rtol=0)
        return vals
    arr = np.array([[data(i) for i in group] for group in IDS]).transpose(2,0,1,3)
    results = summary(arr,META["methods"])
    common = []
    count = total = 0
    for r in rows:
        gt = np.asarray(r["gt"],float)
        total += len(gt)
        w = np.array([[r["runs"][str(i)]["widths"] for i in group] for group in IDS[3:]],float)
        mask = np.isfinite(w).all((0,1)) & np.isfinite(gt)
        count += int(mask.sum())
        if mask.any():
            common.append(np.abs(w[:,:,mask]-gt[mask]).mean(-1))
    a = np.array(common)
    results["common_widths"] = dict(fields=len(a),lines=count,total=total,
        mean_absolute_px=a.mean((0,2)).tolist(),difference=paired(a[:,1]-a[:,0]))
    results["metrics"] = metrics
    for kind in sorted(set(f.split("_")[0] for f in files)):
        v = arr[[f.startswith(kind+"_") for f in files]]
        results[kind] = paired(v[:,4]-v[:,3])
    return results


def external():
    rows = [load(p) for p in sorted((ROOT/"c20").glob("*.json"))]
    assert [r["cell"] for r in rows]==[r["cell"] for r in META["manifest"] if r["c20"]]
    metrics = ["hf","rect","symmetric_mean","energy_ratio"]
    arr = np.array([[[[r["runs"][str(i)][k] for k in metrics] for i in group]
                      for group in IDS[3:]] for r in rows])
    delta = arr[:,1]-arr[:,0]
    mag = np.linalg.norm([r["shift_yx"] for r in rows],axis=1)
    high = np.array([r["cell"] in (47,35,8,15,3) for r in rows])
    result = dict(metrics=metrics,by_method=arr.mean((0,2)).tolist(),difference=paired(delta),
                  median_px=float(np.median(mag)),maximum_px=float(mag.max()),
                  high_px=mag[high].tolist(),median_others_px=float(np.median(mag[~high])),
                  without_top5=paired(delta[~high]))
    for bound in [.5,1,2]:
        if (mag<=bound).any():
            result[f"below_{bound}"]=paired(delta[mag<=bound])
    return result


def subpixel():
    rows = [load(p) for p in sorted((ROOT/"subpixel").glob("*.json"))]
    assert [r["cell"] for r in rows]==[r["cell"] for r in META["manifest"] if r["c20"]]
    arr = np.array([[[r["scores"][str(i)] for i in group] for group in IDS[3:]] for r in rows])
    high = np.array([r["cell"] in (47,35,8,15,3) for r in rows])
    delta = arr[:,1]-arr[:,0]
    return dict(shifts=[0,-.5,.5],means=arr.mean((0,2)).tolist(),
                paired=paired(delta),without_top5=paired(delta[~high]))


if __name__=="__main__":
    body = json.dumps(dict(biosr=biosr(),external=external(),subpixel=subpixel()),allow_nan=False,indent=2)
    path = ROOT/"summary.json"
    if path.exists():
        assert load(path)==json.loads(body)
    else:
        with path.open("x",encoding="utf8") as f:
            f.write(body)
