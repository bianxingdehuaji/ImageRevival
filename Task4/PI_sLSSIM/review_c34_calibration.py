"""Fine angular and radial errors on the same frozen C34 pairs."""
from review_c34_frozen import (
    opt, ids, model, archive, ARCH, metadata, np, torch, zlib, digest, Path, argparse
)


def sweep(axis):
    otf = opt.build_sim_otf(256)
    psf = opt.make_psf_channel(256,256)
    models = {j:[model(i) for i in ids[j]] for j in (3,4)}
    record = metadata()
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
            raw = [opt.forward_sim_stack(o,otf,ph,photons=900.,rng=rng)[0] for o in (x,y)]
            levels = (.25,.5) if axis=="angle_deg" else (.5,1.,2.)
            for offset in [sign*v for v in levels for sign in (-1,1)]:
                k = opt.CARRIERS_CYC_PER_HR
                if axis=="angle_deg":
                    t = np.deg2rad(offset)
                    k = k @ np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
                else:
                    k = k*(1+offset/100)
                for j,fn in [(3,opt.compute_multi_wiener_9ch),(4,opt.compute_aniso_diff_wiener_9ch)]:
                    data = [fn(v.reshape(9,128,128).astype("f"),known_carriers_cyc_hr=k) for v in raw]
                    inputs = [torch.from_numpy(np.concatenate([f,psf])[None]).cuda() for f in data]
                    for rid,m in zip(ids[j],models[j]):
                        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                            p,q = [m(u)[0,0].float().cpu().numpy().clip(0,1) for u in inputs]
                        score = opt.fit_free_score(p,q,x,y,mask)
                        record["rows"].append(dict(suite=suite,idx=idx,seed=seed,run=rid,
                            offset=offset,**{key:float(val) for key,val in score.items()}))
        print(axis,suite,flush=True)
    record.update(axis=axis,sweep_sha=digest(Path(__file__)))
    archive(ARCH/f"{axis}.json",record)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("axis",choices=["angle_deg","radial_percent"])
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.16)
    sweep(parser.parse_args().axis)
