"""Randomized grating pairs with one-axis carrier correction."""
import types,json
from audit_c36_rank1 import estimate, projected, c,np,torch,ARCH,get_model,Path,digest,archive,GROUPS,opt
from report_c34_review import paired

FOLDER=ARCH.parent/"c40"
MODES=("blind","target","other","given","rank1")


def trial(i,models):
    rng=np.random.default_rng(609400+i)
    d=i%3
    rot=np.deg2rad(rng.uniform(-8,8))
    k=opt.CARRIERS_CYC_PER_HR@np.array([[np.cos(rot),-np.sin(rot)],[np.sin(rot),np.cos(rot)]])*rng.uniform(.94,1.06)
    fn=opt.forward_sim_stack
    flow=types.FunctionType(fn.__code__,dict(fn.__globals__,CARRIERS_CYC_PER_HR=k),fn.__name__,fn.__defaults__)
    otf=opt.build_sim_otf(256)
    psf=opt.make_psf_channel(256,256)
    ph=rng.uniform(0,2*np.pi,3)
    offset=rng.uniform(-22,22)
    theta=np.arctan2(*k[d])+np.deg2rad(offset)
    freq=rng.uniform(.242,.279)
    yy,xx=np.indices((256,256))-128
    rr=yy**2+xx**2
    wave=.45*np.exp(-rr/(2*rng.uniform(35,58)**2))*np.cos(
        2*np.pi*freq*(yy*np.sin(theta)+xx*np.cos(theta))+rng.uniform(0,2*np.pi))
    x,y=opt.match_dc_pair(.5+wave,.5-wave,otf)
    out=dict(idx=i,axis=d,truth=k.tolist(),offset=offset,freq=freq,code=digest(Path(__file__)),rows=[])
    for photons in (300,900):
        stacks=[flow(o,otf,ph,photons=photons,rng=rng) for o in (x,y)]
        dc=[t[1].mean(1) for t in stacks]
        leak=float(np.linalg.norm(dc[0]-dc[1])/np.linalg.norm(dc[0]))
        variants=[]
        for t in stacks:
            raw=t[0].reshape(9,128,128).astype("f")
            triad=c.estimate_triad_carriers_2d(*projected(raw),c.build_circular_otf(256,256,cutoff_ratio=.21).astype(float))
            blind=np.array([v[0] for v in triad])
            target,other=blind.copy(),blind.copy()
            target[d]=k[d]
            other[(d+1)%3]=k[(d+1)%3]
            variants.append((raw,dict(blind=blind,target=target,other=other,given=k,rank1=estimate(raw))))
        for mode in MODES:
            inputs,errors=[],[]
            for raw,ks in variants:
                ft=c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=ks[mode])
                if mode=="blind":
                    assert np.max(np.abs(ft-c.compute_aniso_diff_wiener_9ch(raw)))<1e-5
                errors.append((np.linalg.norm(ks[mode]-k,axis=1)*256).tolist())
                inputs.append(torch.from_numpy(np.concatenate([ft,psf])[None]).cuda())
            scores=[]
            for rid,m in models.items():
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    p,q=[m(v)[0,0].float().cpu().numpy().clip(0,1) for v in inputs]
                scores.append(dict(run=rid,**opt.fit_free_score(p,q,x,y,rr<=3600)))
            out["rows"].append(dict(mode=mode,photons=photons,errors=errors,scores=scores,dc=leak))
    return out


def report():
    records=[json.loads(p.read_text()) for p in sorted((FOLDER/"pairs").glob("*.json"))]
    assert len(records)==len({r["idx"] for r in records})==60
    assert all(r["code"]==digest(Path(__file__)) for r in records)
    res={"runs":list(GROUPS[4]),"dc_max":max(t["dc"] for r in records for t in r["rows"])}
    for photons in (300,900):
        out={}
        for mode in MODES:
            rows=[t for r in records for t in r["rows"] if t["mode"]==mode and t["photons"]==photons]
            assert len(rows)==60
            v=np.array([[[s[key] for key in ("cosine","raw_margin")] for s in t["scores"]] for t in rows])
            if mode=="blind":
                blind=v
            if mode=="target":
                target=v
            if mode=="other":
                out["target_minus_other"]=paired(target-v)
            out[mode]=dict(means=v.mean((0,1)).tolist(),delta_blind=paired(v-blind),
                           within_one=float(np.mean(np.array([t["errors"] for t in rows])<=1)))
        res[str(photons)]=out
    dest=FOLDER/"summary.json"
    if dest.exists():
        assert json.loads(dest.read_text())==res
    else:
        archive(dest,res)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.16)
    models={i:get_model(i)[1] for i in GROUPS[4]}
    with torch.inference_mode():
        for i in range(60):
            path=FOLDER/"pairs"/f"{i:02}.json"
            if not path.exists():
                archive(path,trial(i,models))
                print(i,flush=True)
    report()
