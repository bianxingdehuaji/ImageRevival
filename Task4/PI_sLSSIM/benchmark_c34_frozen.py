"""Interleaved wall-clock measurements under shared GPU load. No disk I/O in timed region."""
from review_c34_widths import (ARCH, GROUPS, META, get_model, feature, c, torch, DEVICE,
                               np, tifffile, Path, archive, digest, time)


def measure(raw, rid, arm, model):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ft = feature(arm,raw)
    t1 = time.perf_counter()
    y = c.tiled_infer(model,ft,DEVICE)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    assert np.isfinite(y).all()
    return dict(run=rid,frontend_ms=(t1-t0)*1e3,infer_ms=(t2-t1)*1e3,total_ms=(t2-t0)*1e3,
                extra_mib=(torch.cuda.max_memory_allocated()-baseline)/2**20)


def main():
    models = {group[0]:get_model(group[0]) for group in GROUPS}
    files = sorted((c.BIOSR4_ROOT/"val"/"raw").glob("*.tif"))
    samples = {}
    for p in files:
        samples.setdefault(p.name.split("_")[0],p)
    assert len(samples)==4
    rows = []
    rng = np.random.default_rng(42)
    for size in ("crop","full"):
        for idx,p in enumerate(samples.values()):
            raw = tifffile.imread(p)
            if size=="crop":
                y,x = [n//2-64 for n in raw.shape[-2:]]
                raw = raw[:,y:y+128,x:x+128].copy()
            for rep in range(-1 if idx==0 else 0,4 if size=="crop" else 2):
                for rid in rng.permutation(list(models)).tolist():
                    r = measure(raw,rid,*models[rid])
                    if rep>=0:
                        rows.append(dict(r,size=size,file=p.name,rep=rep,shape=list(raw.shape)))
            print(size,p.name,flush=True)
    archive(ARCH/"cost.json",dict(rows=rows,code=digest(Path(__file__)),gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,cuda=torch.version.cuda,
            models={i:dict(name=META["sha"][str(i)][0],parameters=sum(p.numel() for p in m.parameters()))
                    for i,(_,m) in models.items()}))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.20)
    with torch.inference_mode():
        main()
