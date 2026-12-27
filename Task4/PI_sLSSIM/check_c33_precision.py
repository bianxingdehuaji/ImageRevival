"""Non-TF32 sensitivity check for the disputed Run 136 hit count."""
import torch
import numpy as np
from audit_c33_gratings import b, pair
from c33_oe import ARCH, c, digest, save, source


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    _, path = source(136)
    m = b.build_model("full9")
    m.load_state_dict(torch.load(path, map_location="cpu",weights_only=True)["model_state_dict"])
    m.eval().cuda()
    otf = c.build_sim_otf(256)
    results = []
    for i in range(24):
        gt,raws,seed,_ = pair(i,otf,False,0)
        xs = [torch.from_numpy(np.concatenate([b.compute_arm_hr_feature("full9",r),
              c.make_psf_channel(256,256)])[None]).cuda() for r in raws]
        row = dict(pair=i,noise_seed=seed)
        for kind in ("fp32","bf16"):
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=kind=="bf16"):
                out = [m(x)[0,0].float().cpu().numpy().clip(0,1) for x in xs]
            h,mg,tie = c.cross_pair_score(*out,*gt)
            row[kind] = dict(hit=h,margin=mg,tie=tie)
        results.append(row)
    save(ARCH/"precision_r136.json", dict(source=136,sha256=digest(path),tf32=False,
         deterministic_cudnn=True,rows=results))
    print(results[21], {k:sum(r[k]["hit"] for r in results) for k in ("fp32","bf16")})


if __name__=="__main__":
    main()
