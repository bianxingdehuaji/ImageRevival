"""Post hoc common phases, not per-prediction registration. Apply ramp to windowed DFT."""
from review_c34_widths import (ARCH,GROUPS,META,get_model,feature,c,torch,np,tifffile,
                               Path,archive,digest,json)
from eval_c34_biotisr import predict, ROOT
from scipy import fft


def evaluate(raw,g,models):
    n = len(g)
    fy,fx = np.meshgrid(fft.fftfreq(n),fft.fftfreq(n),indexing="ij")
    rr = np.hypot(fy,fx)
    mask = (rr>=.15)&(rr<=.30)
    window = np.outer(np.hanning(n),np.hanning(n)).astype("f")
    def band(x):
        f = fft.fft2((x-x.mean())*window)[mask]
        return f/np.linalg.norm(f)
    reference = band(g)
    probes = [0,-.5,.5]
    ramps = [np.exp(-2j*np.pi*d*(fy[mask]+fx[mask])) for d in probes]
    def score(x):
        cross = band(x)*reference.conj()
        return [float((cross*r).real.sum()) for r in ramps]
    wf = c.align_raw_stack_to_size(c.norm_raw_01(raw),*g.shape).mean(0)
    res = dict(wf=score(wf))
    for group in GROUPS[3:]:
        ft = feature(models[group[0]][0],raw)
        for i in group:
            res[str(i)] = score(predict(models[i][1],ft))
    return res


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.18)
    models = {i:get_model(i) for group in GROUPS[3:] for i in group}
    for r in META["manifest"]:
        if not r["c20"]:
            continue
        fname = f"cell_{r['cell']:03d}.json"
        dst = ARCH/"subpixel"/fname
        if dst.exists():
            assert json.loads(dst.read_text())["code"]==digest(Path(__file__))
            continue
        raw = tifffile.imread(ROOT/"raw"/r["file"])
        gt = c.norm_gt_01(tifffile.imread(ROOT/"gt"/r["file"]))
        v = evaluate(raw,gt,models)
        prior = json.loads((ARCH.parent/"c34_review"/fname).read_text())
        for j in (3,4):
            for k,i in enumerate(GROUPS[j]):
                assert abs(v[str(i)][0]-prior[j][k][3])<.001
        archive(dst,dict(scores=v,cell=r["cell"],code=digest(Path(__file__))))
        print(fname,flush=True)
