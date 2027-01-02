"""Describe the repeated B-SIM observations, with no independent-field inference."""
from pathlib import Path
from report_c54_response import store,PROJECT_ROOT,hashlib,json,np
D=PROJECT_ROOT/"output/Task4/PI_sLSSIM/archive_records/c53_bsim"


def main():
    inputs=json.loads((D/"inputs.json").read_text())
    code=hashlib.sha256(Path(__file__).with_name("audit_c53_bsim.py").read_bytes()).hexdigest()
    rows=[json.loads((D/"fields"/(key+".json")).read_text()) for key in inputs]
    assert all(r["key"]==key and r["sha"]==inputs[key]["sha256"] and r["code"]==code for key,r in zip(inputs,rows))
    models=["Two","Aniso","C50"]
    sources=["classic","hifi","author","adapted","local","signed"]
    assert len({tuple(v["roi"]) for v in inputs.values()})==1
    assert len(rows)==8
    result=dict(keys=list(inputs),sources=sources,models=models,code=code,
                reference_agreement=[r["ref_corr"] for r in rows])
    for metric in ["wiener","fista","output_band_corr","output_corr"]:
        x=np.array([[[[v[metric] for v in r["scores"][s][m]] for m in models] for s in sources] for r in rows],float)
        assert np.isfinite(x).all()
        z=x.reshape(4,2,*x.shape[1:]).mean(1)
        mean=z.mean((0,3))
        result[metric]=dict(mean=mean.tolist())
        print(metric,np.round(mean,5))
        if metric.startswith("output"):
            continue
        for name,left,right in [("Aniso-Two",1,0),("C50-Aniso",2,1)]:
            gap=x[:,:,left]-x[:,:,right]
            inter=gap[:,1]-gap[:,0]
            by_input=gap.mean(2)
            result[metric][name]=dict(gaps=gap.mean((0,2)).tolist(),
                interaction=inter.mean((0,1)).tolist(),interaction_by_seed=inter.mean(0).tolist(),
                interaction_by_input=inter.mean(1).tolist(),gap_by_input=by_input.tolist(),
                pos_to_neg=((by_input[:,0]>0)&(by_input[:,1]<0)).sum(0).tolist(),
                neg_to_pos=((by_input[:,0]<0)&(by_input[:,1]>0)).sum(0).tolist())
            print(name,"interaction",np.round(inter.mean((0,1)),6))
    k=np.array([[r["k"][s] for s in sources] for r in rows])
    result["radius"]=np.linalg.norm(k,axis=-1).mean((0,2)).tolist()
    result["distance_to_author"]=np.linalg.norm(k-k[:,5:6],axis=-1).mean((0,2)).tolist()
    result["weak_axes"]={m:sum(max(pair)<1.1*min(pair) for r in rows for pair in r["peaks"][m]) for m in rows[0]["peaks"]}
    print("radius",result["radius"],"weak",result["weak_axes"])
    store(D/"summary.json",result)


if __name__=="__main__":
    main()
