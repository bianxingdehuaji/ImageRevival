"""Phase convention controls on the same frozen C34 pairs."""
from review_c34_frozen import (
    opt, ids, model, archive, ARCH, metadata, np, torch, zlib, digest, Path, argparse
)


def sweep():
    otf = opt.build_sim_otf(256)
    psf = opt.make_psf_channel(256,256)
    models = {j:[model(i) for i in ids[j]] for j in (3,4)}
    record = metadata()
    record["code"] = digest(Path(__file__))
    record["rows"] = []
    for suite in ("same_orient_phase_shift","off_axis_angle","phase_order_corrupted"):
        for idx in range(12):
            seed = zlib.crc32(f"c34_{suite}_{idx}_900".encode())
            rng = np.random.default_rng(seed)
            ph = rng.uniform(0, 2*np.pi, 3)
            if suite.startswith("same"):
                x,y,mask = opt.make_same_orient_phase_pair(idx,otf)
            elif suite.startswith("off"):
                x,y,mask = opt.make_off_axis_pair(idx,otf)
            else:
                x,y,mask,_ = opt.make_family_a_oob_pair(idx)
                x,y = opt.match_dc_pair(x,y,otf)
            for step in [0]:
                # Central phase fixed, phase increments become 2pi/3 + step.
                rg = np.random.default_rng(seed)
                assert np.array_equal(ph,rg.uniform(0,2*np.pi,3))
                raw, dc = [], []
                for obj in (x,y):
                    clean = np.stack([opt.forward_sim_stack(obj,otf,ph+step*(j-1))[1][:,j]
                                      for j in range(3)],axis=1)
                    shot = rg.poisson(np.maximum(clean-.04,0)*900)/900+.04
                    rg.normal(0.,0.,size=shot.shape)  # retain baseline RNG stream
                    raw.append(shot)
                    dc.append(clean.mean(1))
                leakage = float(np.linalg.norm(dc[0]-dc[1])/np.linalg.norm(dc[0]))
                k0=opt.CARRIERS_CYC_PER_HR
                ref={}
                for mode,k,order in [("original",k0,[0,1,2]),("cycle",k0,[1,2,0]),
                                     ("reverse",k0,[0,2,1]),("compensate",-k0,[0,2,1]),
                                     ("dc",k0,None)]:
                    stack=[v[:,order] if order else np.repeat(v.mean(1,keepdims=True),3,axis=1) for v in raw]
                    for j,fn in [(3,opt.compute_multi_wiener_9ch),(4,opt.compute_aniso_diff_wiener_9ch)]:
                        data = [fn(v.reshape(9,128,128).astype("f"),known_carriers_cyc_hr=k) for v in stack]
                        inputs = [torch.from_numpy(np.concatenate([f,psf])[None]).cuda() for f in data]
                        for rid,m in zip(ids[j],models[j]):
                            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                                p,q = [m(u)[0,0].float().cpu().numpy().clip(0,1) for u in inputs]
                            if mode=="original":
                                ref[rid]=np.stack([p,q])
                            rmse=float(np.mean((np.stack([p,q])-ref[rid])**2)**.5)
                            score = opt.fit_free_score(p,q,x,y,mask)
                            record["rows"].append(dict(suite=suite,idx=idx,seed=seed,run=rid,
                                rmse_vs_original=rmse,mode=mode,dc_relative=leakage,**{key:float(val) for key,val in score.items()}))
    
            print(suite,idx,flush=True)
    archive(ARCH.parent/"c37"/"conventions.json",record)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.16)
    sweep()
