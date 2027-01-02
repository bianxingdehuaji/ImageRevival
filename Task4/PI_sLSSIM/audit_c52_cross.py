"""C52 fixed-feature inference on 34 internal fields. Two disjoint shards."""
import sys
from run_c50_classic import (AR,OUT,PROJECT_ROOT,classic,private,c,fields,load,archive,
    torch,np,tifffile,predict,digest,spectrum,cosine,source,Path)
from audit_c36_hifi import disambiguate

D=AR/"c52_cross"


@torch.inference_mode()
def main(shard,total):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    assert torch.cuda.is_bf16_supported() and 0<=shard<total
    pairs=load(AR/"c50_classic_aniso/three_seed_summary.json")["pairs"]
    nets=[]
    for i in (0,1):
        group=[]
        for pair in pairs:
            entry=pair["weights"][i]
            _,path=source(entry["run"])
            assert digest(path)==entry["sha256"]
            ck=torch.load(path,map_location="cpu",weights_only=True)
            assert ck["seed"]==pair["seed"]
            net=c.build_model(ck["arm"])
            net.load_state_dict(ck["model_state_dict"])
            group.append(net.eval().to("cuda",memory_format=torch.channels_last))
        nets.append(group)
    jobs=[(folder,name) for split,folder,name,_ in fields() if split=="val"]
    assert len(jobs)==34
    code=digest(Path(__file__))
    for folder,name in jobs[shard::total]:
        dest=D/"fields"/(name+".json")
        if dest.exists():
            assert load(dest)["code"]==code
            continue
        meta=load(OUT/"val"/dest.name)
        for key in ("raw","gt"):
            assert digest(folder/key/name)==meta[key]
        raw=tifffile.imread(folder/"raw"/name)
        gt=c.norm_gt_01(tifffile.imread(folder/"gt"/name))
        ref=spectrum(gt)
        src=AR/"c35/hifi"/dest.name
        assert load(src)["file"]==name
        hk,_=disambiguate(raw,load(src)["params"])
        ks={}
        scores={}
        def score(net):
            pred=predict(net,feat)
            return [float(v) for v in (*c.compute_psnr_ssim(pred,gt),
                    *(cosine(a,b) for a,b in zip(spectrum(pred),ref)))]
        for label,k in (("classic",classic(raw)),("triad",None),("hifi",hk)):
            def capture(*args,**kwargs):
                t=c.estimate_triad_carriers_2d(*args,**kwargs)
                used=np.array([v[0] for v in t])
                assert used.shape==(3,2) and np.isfinite(used).all()
                if k is not None:
                    np.testing.assert_allclose(used,k,atol=1e-9)
                ks[label]=used.tolist()
                return t
            feat=private(c.compute_aniso_diff_wiener_9ch,estimate_triad_carriers_2d=capture)(
                raw,known_carriers_cyc_hr=k)
            scores[label]=[[score(net) for net in group] for group in nets]
        archive(dest,dict(file=name,code=code,raw=meta["raw"],gt=meta["gt"],params=digest(src),k=ks,scores=scores))
        print(name,flush=True)


if __name__=="__main__":
    main(*map(int,sys.argv[1:]))
