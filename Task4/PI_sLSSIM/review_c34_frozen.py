"""Independent frozen evaluation. Only new JSON artifacts, no training/DB writes."""
from pathlib import Path
import argparse
import json
import zlib
from eval_c34_biotisr import (
    ROOT, b, c, source, digest, manifest, features, predict, bounds,
    stretch, cosine, sim, np, torch, fft, tifffile
)
import audit_c34_optical_specificity as opt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCH = PROJECT_ROOT / "output/Task4/PI_sLSSIM/archive_records/c34_review"
ids = [[136,152,153],[138,141,142],[140,143,144],[162,163,164],[173,195,197]]
names = ["Full9","TwoStage","Eq","MW","Aniso"]


def model(i):
    _, path = source(i)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = b.build_model(ck["arm"]) if i < 160 else c.build_model(ck["arm"])
    m.load_state_dict(ck["model_state_dict"], strict=True)
    return m.eval().to("cuda", memory_format=torch.channels_last)


def provenance():
    return {str(i): [source(i)[0], digest(source(i)[1])] for group in ids for i in group}


def archive(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, allow_nan=False)
    with path.open("x", encoding="utf8") as handle:
        handle.write(data)


def metadata():
    return dict(methods=names, runs=ids, seeds=[42,123,2026], sha=provenance(),
                code=digest(Path(__file__)), torch=torch.__version__, gpu=torch.cuda.get_device_name())


def phase():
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
            for deg in [0,1,-1,3,-3,5,-5,None]:
                k = opt.CARRIERS_CYC_PER_HR
                if deg is None:
                    k = None
                elif deg:
                    t = np.deg2rad(deg)
                    k = k @ np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
                for flip in ([False,True] if deg in (0,None) else [False]):
                    order = [0,2,1] if flip else [0,1,2]
                    for j,fn in [(3,opt.compute_multi_wiener_9ch),(4,opt.compute_aniso_diff_wiener_9ch)]:
                        inputs = []
                        for v in raw:
                            stack = v[:,order].reshape(9,128,128).astype("f")
                            f = fn(stack,known_carriers_cyc_hr=k)
                            inputs.append(torch.from_numpy(np.concatenate([f,psf])[None]).cuda())
                        for rid,m in zip(ids[j],models[j]):
                            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                                p,q = [m(u)[0,0].float().cpu().numpy().clip(0,1) for u in inputs]
                            score = opt.fit_free_score(p,q,x,y,mask)
                            record["rows"].append(dict(suite=suite,idx=idx,seed=seed,run=rid,
                                deg=deg,flip=flip,**{key:float(val) for key,val in score.items()}))
            print(suite,idx,flush=True)
    archive(ARCH/"phase.json",record)

def spectrum(x):
    n = len(x)
    win = np.hanning(n).astype("f")
    r = np.hypot(fft.fftfreq(n)[:,None],fft.fftfreq(n))
    z = fft.fft2((x-x.mean())*win[:,None]*win[None,:])
    return [z[(r>=u)&(r<=v)] for u,v in [(.15,.30),(.22,.34)]]


def corr(x,y):
    return cosine(x-x.mean(),y-y.mean())


def external():
    models = [[model(i) for i in group] for group in ids]
    rows = manifest()
    record = metadata()
    record.update(manifest=rows, metrics=["r","fg_r","ssim99","hf","signed_r","signed_hf",
                                         "signed_hf22","ssim999_nonnegative"])
    meta = ARCH/"external.json"
    if meta.exists():
        assert json.loads(meta.read_text()) == record
    else:
        archive(meta,record)
    for r in rows:
        dest = ARCH/f"cell_{r['cell']:03d}.json"
        if dest.exists():
            assert np.array(json.loads(dest.read_text())).shape == (5,3,8)
            continue
        raw = tifffile.imread(ROOT/"raw"/r["file"])
        g = tifffile.imread(ROOT/"gt"/r["file"]).astype("f")
        h = b.norm_gt_01(g)
        fg = h>np.percentile(h,90)
        hs = spectrum(h)[0]
        gs = spectrum(g)
        y = stretch(h,np.percentile(h,[1,99]))
        yy = stretch(g,bounds(g))

        def score(x):
            xs = spectrum(x)
            return [corr(x,h),corr(x[fg],h[fg]),sim(stretch(x,np.percentile(x,[1,99])),y),
                    cosine(xs[0],hs),corr(x,g),cosine(xs[0],gs[0]),cosine(xs[1],gs[1]),
                    sim(stretch(x,bounds(x)),yy)]

        res = []
        for group,fn in zip(models,[
            lambda:features("full9","full9",raw),
            lambda:features("two_stage","sim_demod_rcan",raw),
            lambda:opt.compute_eq_blind_demod_gated_9ch(raw)[0],
            lambda:opt.compute_multi_wiener_9ch(raw),
            lambda:opt.compute_aniso_diff_wiener_9ch(raw)
        ]):
            f = fn()
            res.append([score(predict(m,f)) for m in group])
        archive(dest,res)
        print(dest.name,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=["external","phase"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.19)
    (external if args.task=="external" else phase)()
