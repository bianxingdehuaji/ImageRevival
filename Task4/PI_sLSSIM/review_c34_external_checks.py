"""C20 post hoc sensitivity. No alignment or optimization of network outputs."""
from review_c34_widths import (ARCH,GROUPS,META,get_model,feature,c,torch,np,tifffile,
                               Path,archive,digest,json)
from eval_c34_biotisr import predict, ROOT
from scipy import fft
from skimage.registration import phase_cross_correlation
from scipy.ndimage import gaussian_filter


def eval_field(raw, gt, models, previous):
    n = len(gt)
    f = fft.fftfreq(n)
    rr = np.hypot(f[:,None],f[None,:])
    mask = (rr>=.15)&(rr<=.30)
    h = np.hanning(n).astype("f")
    windows = [h[:,None]*h[None,:],1.]
    def spectrum(x,win):
        z = fft.fft2((x-x.mean())*win)[mask]
        return z/np.linalg.norm(z)
    ref = [spectrum(gt,win) for win in windows]
    wf = c.align_raw_stack_to_size(c.norm_raw_01(raw),*gt.shape).mean(0)
    # Diagnostic shift in HR pixels to bring WF to low-pass GT. Never applied.
    low = [(gaussian_filter(im,2)-gaussian_filter(im,12))*windows[0] for im in (gt,wf)]
    shift = phase_cross_correlation(*low,upsample_factor=10,normalization=None)[0]
    result = dict(shift_yx=shift.tolist(),runs={})
    for j in (3,4):
        group = GROUPS[j]
        ft = feature(models[group[0]][0],raw)
        for k,i in enumerate(group):
            x = predict(models[i][1],ft)
            z = spectrum(x,windows[0])
            def score(v):
                return float(np.vdot(v,ref[0]).real)
            hf = score(z)
            assert abs(hf-previous[j][k][3])<.001
            # Symmetric +/-1 pixel probes applied to image before windowing.
            offsets = [score(spectrum(np.roll(x,d,axis),windows[0]))
                       for axis in (0,1) for d in (-1,1)]
            result["runs"][i] = dict(hf=hf,rect=float(np.vdot(spectrum(x,1.),ref[1]).real),
                shifts=offsets,symmetric_mean=float(np.mean(offsets)),
                energy_ratio=float(np.linalg.norm(fft.fft2((x-x.mean())*windows[0])[mask])/
                                   np.linalg.norm(fft.fft2((gt-gt.mean())*windows[0])[mask])))
    return result


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.18)
    models = {i:get_model(i) for group in GROUPS[3:] for i in group}
    for r in META["manifest"]:
        if not r["c20"]:
            continue
        fname = f"cell_{r['cell']:03d}.json"
        path = ARCH/"c20"/fname
        if path.exists():
            assert json.loads(path.read_text())["code"]==digest(Path(__file__))
            continue
        previous = json.loads((ARCH.parent/"c34_review"/fname).read_text())
        raw = tifffile.imread(ROOT/"raw"/r["file"])
        gt = c.norm_gt_01(tifffile.imread(ROOT/"gt"/r["file"]))
        row = eval_field(raw,gt,models,previous)
        archive(path,dict(row,cell=r["cell"],code=digest(Path(__file__))))
        print(fname,flush=True)
