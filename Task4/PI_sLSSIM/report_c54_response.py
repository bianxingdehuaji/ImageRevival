"""C54 paired configuration summaries without model imports."""
from pathlib import Path
import json,hashlib
import numpy as np

PROJECT_ROOT=Path(__file__).resolve().parents[2]
D=PROJECT_ROOT/"output/Task4/PI_sLSSIM/archive_records/c54_response"


def paired(x):
    draws=np.random.default_rng(42).integers(len(x),size=(10000,len(x)))
    return dict(mean=x.mean(0).tolist(),ci=np.quantile(x[draws].mean(1),[.025,.975],axis=0).T.tolist(),
                positive=(x>0).sum(0).tolist())


def store(p,result):
    if p.exists():
        assert json.loads(p.read_text())==result
    else:
        p.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")


def main():
    code=hashlib.sha256(Path(__file__).with_name('audit_c54_response.py').read_bytes()).hexdigest()
    paths=sorted((D/"fields").glob("*.json"))
    assert len(paths)==72
    z=[json.loads(p.read_text()) for p in paths]
    assert all(r["code"]==code and len(r["rows"])==25 for r in z)
    names=["Two","Aniso","C50"]
    results=dict(models=names,code=code,max_dc_leak=max(r["leak"] for r in z))
    for light in [900,300]:
        for mod in [.8,.4]:
            rows=[r for r in z if r["photons"]==light and r["mod"]==mod]
            assert [r["j"] for r in rows]==list(range(18))
            grid=[(v["kind"],v["value"]) for v in rows[0]["rows"]]
            assert len(set(grid))==25 and all([(v["kind"],v["value"]) for v in r["rows"]]==grid for r in rows)
            arr=np.array([[[[s["cosine"] for s in v["scores"][m]] for m in names] for v in r["rows"]] for r in rows])
            assert arr.shape==(18,25,3,3) and np.isfinite(arr).all()
            base=arr[:,0]
            tag=f"{light}_{mod}"
            out=results[tag]=dict(base=paired(base.mean(-1)),signed_mean=arr.mean((0,3)).tolist(),
                                  grid=[list(v) for v in grid])
            print(tag,"base",np.round(base.mean((0,2)),4))
            for kind in ("radius","angle","phase"):
                entries=out[kind]=[]
                for v in sorted({abs(t) for k,t in grid if k==kind}):
                    y=arr[:,[grid.index((kind,s*v)) for s in (-1,1)]].mean(1)
                    drop=(base-y).mean(-1)
                    entries.append(dict(level=v,cosine=paired(y.mean(-1)),drop=paired(drop),
                        drop_by_seed=(base-y).mean(0).tolist(),
                        family_drop=drop.reshape(3,6,3).mean(1).tolist(),
                        drop_diff=paired(np.column_stack((drop[:,1]-drop[:,0],drop[:,2]-drop[:,1])))))
                print(kind,"end drop",np.round(entries[-1]["drop"]["mean"],5))
    store(D/"summary.json",results)


if __name__=="__main__":
    main()
