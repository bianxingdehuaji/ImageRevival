"""Aggregate within a single ROI, keeping the acquisition series visible."""
from report_c53_bsim import D,hashlib,Path,json,np,store


def main():
    main_result=json.loads((D/"summary.json").read_text())
    models=main_result["models"]
    sources=main_result["sources"]
    rows=[]
    for key in main_result["keys"]:
        rec=json.loads((D/"support"/(key+".json")).read_text())
        assert rec["source"]==hashlib.sha256((D/"fields"/(key+".json")).read_bytes()).hexdigest()
        assert rec["code"]==hashlib.sha256(Path(__file__).with_name("audit_c53_support.py").read_bytes()).hexdigest()
        rows.append(rec)
    result=dict(keys=main_result["keys"],sources=sources,models=models,
        bands=["0.13-0.20","0.13-0.20 reachable","HF15","HF22"],
        coverage=rows[0]["coverage"],max_replay_error=max(r["max_replay_error"] for r in rows))
    print("sampling coverage",result["coverage"],"replay error",result["max_replay_error"])
    for ref in ["wiener","fista"]:
        x=np.array([[[[v[ref] for v in r["scores"][s][m]] for m in models] for s in sources] for r in rows])
        assert x.shape==(8,6,3,3,2) and np.isfinite(x).all()
        mean=x.mean((0,3))
        d=x[:,:,1]-x[:,:,0]
        result[ref]=dict(mean=mean.tolist(),series_gaps=d.mean(2).reshape(4,2,6,2).mean(1).tolist(),
            frac_energy=np.mean([r["power"][ref] for r in rows],0).tolist(),
            interaction=(d[:,1]-d[:,0]).mean((0,1)).tolist())
        print(ref,"gaps",np.round(mean[:,1]-mean[:,0],5),"power",result[ref]["frac_energy"])
    store(D/"support_summary.json",result)


if __name__=="__main__":
    main()
