"""C61 supplement. Fill C44 phase controls and C54 main light condition only."""
from audit_plan_c61 import D,RUNS,private,digest,Path,source,model,load,torch,OUT,c,archive,AR
from audit_c44_bridge import simulation
from audit_c54_response import OTF,MASK,grid,objects,opt,b,np
from eval_c34_biotisr import predict


def features(raw,k):
    yield "C50",c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k)


def mw(raw,k,d,phase):
    def estimate(*args,**kw):
        tri=list(c.estimate_triad_carriers_2d(*args,**kw))
        z,p,h=tri[d]
        np.testing.assert_allclose(z,k[d],atol=1e-10)
        tri[d]=(z,p+phase,h)
        return tri
    return private(c.compute_multi_wiener_9ch,estimate_triad_carriers_2d=estimate)(raw,known_carriers_cyc_hr=k)


@torch.inference_mode()
def main():
    torch.backends.cudnn.benchmark=True
    torch.set_num_threads(1)
    assert torch.cuda.is_bf16_supported()
    known={int(i):r["sha"] for i,r in load(OUT/"manifest.json")["models"].items()}
    for pair in load(AR/"c50_classic_aniso/three_seed_summary.json")["pairs"]:
        w=pair["weights"][1]
        known[w["run"]]=w["sha256"]
    assert all(digest(source(i)[1])==known[i] for ids in RUNS.values() for i in ids)
    nets={k:[model(i) for i in RUNS[k]] for k in ("C50","Full_MW","MW_no_hf")}
    code=digest(Path(__file__))
    for suite in ("same_orient_phase_shift","off_axis_angle"):
        for i in range(12):
            dest=D/suite/f"{i:02}.json"
            if dest.exists():
                assert load(dest)["code"]==code
                continue
            r=private(simulation,features=features)(nets,suite,i)
            ref=OUT/suite/dest.name
            old=load(ref)
            assert r["dc"]==old["dc"] and old["stamp"]==digest(OUT/"manifest.json")
            for mode in r["scores"]:
                r["scores"][mode].update(old["scores"][mode])
            archive(dest,dict(r,code=code,source=digest(ref)))
        print(suite,flush=True)
    for j in range(18):
        dest=D/"response"/f"{j:02}.json"
        if dest.exists():
            assert load(dest)["code"]==code
            continue
        ref=AR/"c54_response/fields"/f"{j:02}_900_8.json"
        prev=load(ref)
        assert prev["code"]==digest(Path(__file__).with_name("audit_c54_response.py"))
        rng=np.random.default_rng(540000+j)
        x,y=objects(prev["family"],j,rng)
        ph=rng.uniform(0,2*np.pi,3)
        raws=[opt.forward_sim_stack(z,OTF,ph,modulation=.8,photons=900,rng=rng)[0].reshape(9,128,128).astype("f") for z in (x,y)]
        for row,(kind,v,k,phase) in zip(prev["rows"],grid(j%3),strict=True):
            assert (row["kind"],row["value"])==(kind,v)
            ft=[mw(r,k,j%3,phase) for r in raws]
            for name in ("Full_MW","MW_no_hf"):
                f1,f2=ft if name=="Full_MW" else [c.adapt_feature_for_arm("mw_no_hf_retrain",f) for f in ft]
                row["scores"][name]=[opt.fit_free_score(predict(m,f1),predict(m,f2),x,y,MASK) for m in nets[name]]
        archive(dest,dict(j=j,code=code,source=digest(ref),rows=prev["rows"]))
        print(j,flush=True)


if __name__=="__main__":
    main()
