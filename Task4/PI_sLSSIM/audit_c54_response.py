"""C54 frozen matched-DC carrier and phase perturbations, no DB writes."""
from audit_c46_transfer import K, OTF, MASK, objects, feature, opt, private
from audit_c44_bridge import (AR,OUT,b,c,model,load,source,digest,torch,archive,Path,np)
import sys

D=AR/"c54_response"
GROUPS={"Two":[138,141,142],"Aniso":[173,195,197],"C50":[219,221,220]}


def frozen():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    assert torch.cuda.is_bf16_supported()
    hashes={int(i):m["sha"] for i,m in load(OUT/"manifest.json")["models"].items()}
    for pair in load(AR/"c50_classic_aniso/three_seed_summary.json")["pairs"]:
        w=pair["weights"][1]
        hashes[w["run"]]=w["sha256"]
    assert all(digest(source(i)[1])==hashes[i] for ids in GROUPS.values() for i in ids)
    return {name:[model(i) for i in ids] for name,ids in GROUPS.items()}


def two(raw,k,d,phase):
    seen=[]
    def estimate(dc,ac,init,otf,**kwargs):
        i=len(seen)
        z,p,h=b._blind_estimate_direction(dc,ac,init,otf,refine_carrier=False)
        np.testing.assert_allclose(z,k[i],atol=1e-10)
        seen.append(i)
        return z,p+(phase if i==d else 0.),h
    rec=private(b.sim_demod_generic,DEFAULT_CARRIERS_CYC_PER_HR=k,_blind_estimate_direction=estimate)(raw)
    assert len(seen)==3
    return np.repeat(rec[None],9,axis=0)


def grid(d):
    yield "base",0.,K,0.
    for kind,start in [("radius",.5),("angle",.25),("phase",.125)]:
        for m in (1,2,4,8):
            for sign in (-1,1):
                v=start*m*sign
                k=K.copy()
                if kind=="radius":
                    k[d]*=1+v/100.
                if kind=="angle":
                    t=np.deg2rad(v)
                    k[d]=K[d]@np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
                yield kind,v,k,v if kind=="phase" else 0.


def score(models,raws,x,y,d):
    psf=b.make_psf_channel(256,256)
    rows=[]
    for kind,v,k,phase in grid(d):
        inputs={}
        for label in ("Two","Aniso"):
            ft=[two(r,k,d,phase) if label=="Two" else feature(r,k,d,phase)[0] for r in raws]
            stack=np.stack([np.concatenate((f,psf)).astype("f") for f in ft])
            inputs[label]=torch.from_numpy(stack).to("cuda",memory_format=torch.channels_last)
        inputs["C50"]=inputs["Aniso"]
        res={}
        for name,nets in models.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                preds=torch.stack([m(inputs[name])[:,0] for m in nets]).float().clamp(0,1).cpu().numpy()
            res[name]=[opt.fit_free_score(a,b_,x,y,MASK) for a,b_ in preds]
        rows.append(dict(kind=kind,value=v,scores=res))
    return rows


@torch.inference_mode()
def main(shard,total):
    nets=frozen()
    for j in range(shard,18,total):
        family=("grating","texture","curve")[j//6]
        rng=np.random.default_rng(540000+j)
        x,y=objects(family,j,rng)
        ph=rng.uniform(0,2*np.pi,3)
        for light,mod in ((900,.8),(300,.8),(900,.4),(300,.4)):
            p=D/"fields"/f"{j:02}_{light}_{int(10*mod)}.json"
            both=[opt.forward_sim_stack(z,OTF,ph,modulation=mod,photons=light,rng=rng) for z in (x,y)]
            if p.exists():
                assert load(p)["code"]==digest(Path(__file__))
                continue
            dc=[z[1].mean(1) for z in both]
            leak=float(np.linalg.norm(dc[0]-dc[1])/np.linalg.norm(dc[0]))
            assert leak<1e-6
            raws=[z[0].reshape(9,128,128).astype("f") for z in both]
            rows=score(nets,raws,x,y,j%3)
            archive(p,dict(j=j,family=family,photons=light,mod=mod,leak=leak,runs=GROUPS,
                           code=digest(Path(__file__)),rows=rows))
            print(p.name,flush=True)


if __name__=="__main__":
    main(*map(int,sys.argv[1:]))
