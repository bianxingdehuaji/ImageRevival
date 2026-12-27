"""Frozen MT diagnostics. Alter only the carrier search; identical downstream weights."""
from review_c34_widths import b,c,torch,np,tifffile,Path,digest,archive,get_model,ARCH,META,GROUPS
from eval_c34_biotisr import ROOT,predict,cosine
from review_c34_frozen import spectrum
from c38_gpu import aniso
import c38_gpu
import types,json


def transferred(raw,k):
    # Same two-stage formula. Use a private function namespace to fix the supplied k.
    def estimate(dc,ac,init,otf,**kwargs):
        return b._blind_estimate_direction(dc,ac,init,otf,refine_carrier=False)
    fn = b.sim_demod_generic
    env = dict(fn.__globals__,DEFAULT_CARRIERS_CYC_PER_HR=k,_blind_estimate_direction=estimate)
    rec = types.FunctionType(fn.__code__,env,fn.__name__,fn.__defaults__)(raw)
    return np.repeat(rec[None],9,axis=0)


def main():
    mt = json.loads((ARCH/"mt.json").read_text())
    models = {i:get_model(i)[1] for j in (1,4) for i in GROUPS[j]}
    jobs = [(c.BIOSR4_ROOT/"val",name,np.array(row)[:,:,0]) for name,row in zip(mt["names"],mt["values"])]
    for r in META["manifest"]:
        if r["c20"]:
            old = json.loads((ARCH.parent/"c34_review"/f"cell_{r['cell']:03d}.json").read_text())
            jobs.append((ROOT,r["file"],np.array(old)[:,:,3]))
    assert len(jobs)==52
    for folder,name,old in jobs:
        out = ARCH.parent/"c36"/(name+".json")
        if out.exists():
            assert json.loads(out.read_text())["gpu_sha"]==digest(Path(c38_gpu.__file__))
            continue
        raw = tifffile.imread(folder/"raw"/name)
        gt = c.norm_gt_01(tifffile.imread(folder/"gt"/name))
        ref = spectrum(gt)
        def scores(ft,j):
            return [[cosine(a,b_) for a,b_ in zip(spectrum(predict(models[i],ft)),ref)] for i in GROUPS[j]]
        record = dict(file=name,gpu_sha=digest(Path(c38_gpu.__file__)),code=digest(Path(__file__)),
                      two_original=old[1].tolist(),aniso_original=old[4].tolist())
        for label,full in [("half",False),("full",True)]:
            feat,k,phi,coh = aniso(raw,full)
            a = scores(feat,4)
            if not full:
                assert abs(np.array(a)[:,0]-old[4]).max()<.001
            t = scores(transferred(raw,k),1)
            record[label] = dict(k=k.tolist(),phi=phi,coh=coh,aniso=a,two=t)
        archive(out,record)
        print(name,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.22)
    main()
