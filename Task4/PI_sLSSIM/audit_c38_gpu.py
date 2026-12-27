"""Compare CPU and CUDA feature precision and timings before permitting diagnostic use."""
from review_c34_widths import c,np,torch,ARCH,time,tifffile,Path,digest,archive,get_model
from eval_c34_biotisr import ROOT,predict
from c38_gpu import aniso
import c38_gpu


def measure(fn,raw):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn(raw)
    torch.cuda.synchronize()
    return out,time.perf_counter()-t


def main():
    base = c.BIOSR4_ROOT/"val/raw"
    cases = [sorted(base.glob(k+"*.tif"))[0] for k in ("CCPs","ER","Factin","Microtubules")]
    cases += [ROOT/"raw"/f"Microtubules_Cell_{i:03d}_level_02.tif" for i in (2,3,8,15,35,47)]
    _,m = get_model(173)
    for j,p in enumerate(cases):
        raw = tifffile.imread(p)
        if j==0:
            aniso(raw)
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        if j%2==0:
            cpu,t1 = measure(c.compute_aniso_diff_wiener_9ch,raw)
        (v,k,a,co),t2 = measure(aniso,raw)
        mem = (torch.cuda.max_memory_allocated()-start)/2**20
        if j%2:
            cpu,t1 = measure(c.compute_aniso_diff_wiener_9ch,raw)
        x,y = predict(m,cpu),predict(m,v)
        err = float(abs(v-cpu).max())
        rmse = float(np.mean((x-y)**2)**.5)
        print(p.name,t1,t2,err,rmse,mem,flush=True)
        assert err<.0005 and rmse<.0005
        archive(ARCH.parent/"c38"/(p.name+".json"),dict(file=p.name,cpu_s=t1,gpu_s=t2,
            err=err,rmse=rmse,delta_mib=mem,run=173,k=k.tolist(),coherence=co,
            code=digest(Path(c38_gpu.__file__))))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.21)
    main()
