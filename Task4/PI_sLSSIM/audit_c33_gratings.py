"""Frozen C24 replay for OE. Run IDs refer to the source checkpoints."""
import zlib
import numpy as np
import torch
from c33_oe import ARCH, PROTOCOL, c, digest, save, source, status
from Task4.PI_sLSSIM import audit_weekly_report_suppl as w, run_c27_biosr4 as b

GROUPS = {"full9": [136,152,153], "dfcan_1x": [137,154,155],
          "fullstem": [139,156,157], "eq_fullstem": [140,143,144]}


def pair(i, otf, matched, repeat):
    key = f"famA_{i}_900.0" + (f"_rep{repeat}" if repeat else "")
    seed = zlib.crc32(key.encode()) & 0xffffffff
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2*np.pi, 3)
    a, b0, mask, _ = c.make_family_a_oob_pair(i)
    if matched:
        delta = np.fft.ifft2(np.fft.fft2(a-b0)*(otf > 0)).real
        a, b0 = a - delta/2, b0 + delta/2
        base = max(0., -a.min(), -b0.min())
        a, b0 = a+base, b0+base
    (ra, ca), (rb, cb) = [c.forward_sim_stack(z, otf, phases, photons=900., rng=rng) for z in (a,b0)]
    dc = (ca-cb).mean(1)
    ac = ca-cb-dc[:,None]
    ratio = float(np.linalg.norm(dc)/np.linalg.norm(ac))
    if matched and ratio > 1e-8:
        raise ValueError(f"DC residual {ratio}")
    return (a,b0,mask), [x.reshape(9,128,128).astype(np.float32) for x in (ra,rb)], seed, ratio


def main():
    device = torch.device("cuda")
    otf = c.build_sim_otf(256)
    models, info = {}, {}
    for arm, ids in GROUPS.items():
        for rid in ids:
            name, path = source(rid)
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            assert ckpt["arm"] == arm
            model = b.build_model(arm)
            model.load_state_dict(ckpt["model_state_dict"])
            models[rid] = model.eval().to(device)
            info[rid] = dict(name=name, seed=ckpt["seed"], sha256=digest(path))
    for matched, blind, repeat in [(False,False,0),(False,True,0),(True,False,0),
                                    (True,True,0),(True,True,1),(True,True,2)]:
        label = f"grating_match{int(matched)}_blind{int(blind)}_rep{repeat}"
        file = ARCH / (label + ".json")
        if file.exists():
            continue
        rows = []
        for i in range(24):
            gt, raws, seed, ratio = pair(i, otf, matched, repeat)
            row = dict(pair=i, noise_seed=seed, dc_ac_ratio=ratio, scores={})
            for arm, ids in GROUPS.items():
                if arm in ("full9","dfcan_1x"):
                    features = [b.compute_arm_hr_feature(arm,r) for r in raws]
                else:
                    features = [w.build_stem_feat(r, arm=="eq_fullstem", True,
                                None if blind else c.CARRIERS_CYC_PER_HR) for r in raws]
                for rid in ids:
                    pred = [w.infer_256(models[rid], f, device) for f in features]
                    hit, margin, tie = c.cross_pair_score(*pred,*gt)
                    row["scores"][rid] = dict(hit=hit,margin=margin,tie=tie)
            rows.append(row)
            status("probe", state=label, pairs=len(rows))
        totals = {rid:sum(r["scores"][rid]["hit"] for r in rows) for rid in models}
        save(file, dict(protocol=digest(PROTOCOL), models=info, matched=matched, blind=blind,
                        repeat=repeat, photons=900, hits=totals, rows=rows))
        print(label, totals)
    status("probe", state="complete")


if __name__ == "__main__":
    main()
