"""Matched timing, including transfer and RCAN. Results under concurrent load only."""
from review_c34_widths import c,torch,np,ARCH,time,Path,digest,tifffile,get_model,archive
from eval_c34_biotisr import ROOT
from c38_gpu import aniso


def measure(raw,m,gpu):
    torch.cuda.synchronize()
    t=time.perf_counter()
    ft=aniso(raw)[0] if gpu else c.compute_aniso_diff_wiener_9ch(raw)
    torch.cuda.synchronize()
    prep=time.perf_counter()-t
    out=c.tiled_infer(m,ft,torch.device("cuda"))
    torch.cuda.synchronize()
    return out,prep,time.perf_counter()-t


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.23)
    _,m=get_model(173)
    folder=c.BIOSR4_ROOT/"val/raw"
    paths=[sorted(folder.glob(key+"*.tif"))[1] for key in ["CCPs","ER","Factin","Microtubules"]]
    paths+=[ROOT/"raw"/f"Microtubules_Cell_{i:03d}_level_02.tif" for i in (4,5,6,9)]
    rows=[]
    with torch.inference_mode():
        raw=tifffile.imread(paths[0])
        measure(raw,m,False)
        measure(raw,m,True)
        for j,p in enumerate(paths):
            raw=tifffile.imread(p)
            values={k:measure(raw,m,k) for k in ([True,False] if j%2 else [False,True])}
            x,t1,t2=values[False]
            y,t3,t4=values[True]
            rmse=float(np.sqrt(np.mean((x-y)**2)))
            print(p.name,t2,t4,rmse,flush=True)
            rows.append(dict(file=p.name,cpu=t2,gpu=t4,prep_cpu=t1,prep_gpu=t3,rmse=rmse))
    archive(ARCH.parent/"c38/pipeline.json",dict(run=173,code=digest(Path(__file__)),rows=rows))
