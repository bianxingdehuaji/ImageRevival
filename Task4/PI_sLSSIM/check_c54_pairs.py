"""Check the 900 photon, 0.8 modulation endpoint levels and all sample counts."""
from report_c54_response import D,store,json,paired,np

def main():
    res={}
    total=0
    for path in (D/"fields").glob("*.json"):
        r=json.loads(path.read_text())
        for v in r["rows"]:
            for m,ids in r["runs"].items():
                assert len(ids)==len(v["scores"][m])==3
                for s in v["scores"][m]:
                    assert np.isfinite(s["raw_margin"]) and abs(s["cosine"])<=1 and s["hit"] in (0,1)
                    total+=1
    assert total==16200
    files=sorted((D/"fields").glob("*_900_8.json"))
    raw=[json.loads(f.read_text()) for f in files]
    assert len(files)==18
    for name,level in [('base',0.),('radius',4.),('angle',2.),('phase',1.)]:
        z=np.array([[[[s['cosine'] for s in v['scores'][m]] for m in ('Two','Aniso','C50')]
                     for v in r['rows'] if v['kind']==name and abs(v['value'])==level] for r in raw]).mean((1,3))
        res[name]=paired((z[:,2]-z[:,1])[:,None])
    store(D/"endpoint_gaps.json",res)
    print(total,"pair scores verified")


if __name__=="__main__":
    main()
