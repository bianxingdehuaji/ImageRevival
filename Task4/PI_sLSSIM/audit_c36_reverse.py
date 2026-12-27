"""Reverse carrier exchange. Capture the actual classical refined k, then feed it to Aniso."""
from review_c34_widths import b,c,torch,np,tifffile,Path,digest,archive,get_model,ARCH,META,GROUPS
from eval_c34_biotisr import ROOT,predict,cosine
from review_c34_frozen import spectrum
import types,json


def main():
    models = {i:get_model(i)[1] for j in (1,4) for i in GROUPS[j]}
    cases = sorted((ARCH.parent/"c36").glob("*.json"))
    assert len(cases)==52
    for p in cases:
        prev = json.loads(p.read_text())
        out = ARCH.parent/"c36/reverse"/p.name
        if out.exists():
            continue
        name = prev["file"]
        folder = ROOT if name.endswith("02.tif") else c.BIOSR4_ROOT/"val"
        raw = tifffile.imread(folder/"raw"/name)
        gt = c.norm_gt_01(tifffile.imread(folder/"gt"/name))
        ref = spectrum(gt)
        def scores(ft,j):
            return [[cosine(x,y) for x,y in zip(spectrum(predict(models[i],ft)),ref)] for i in GROUPS[j]]
        ks = []
        def capture(*args,**kwargs):
            result = b._blind_estimate_direction(*args,**kwargs)
            ks.append(result[0])
            return result
        fn = b.sim_demod_generic
        env = dict(fn.__globals__,_blind_estimate_direction=capture)
        rec = types.FunctionType(fn.__code__,env,fn.__name__,fn.__defaults__)(raw)
        t = scores(np.repeat(rec[None],9,axis=0),1)
        assert abs(np.array(t)[:,0]-prev["two_original"]).max()<.001
        k = np.array(ks)
        assert k.shape==(3,2)
        a = scores(c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k),4)
        archive(out,dict(file=name,code=digest(Path(__file__)),classic_k=k.tolist(),two=t,aniso=a))
        print(name,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.18)
    main()
