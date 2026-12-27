"""Exploratory follow-up after C38 primary results, no tuning, original C38 remains unchanged."""
from eval_c38_external import ROOT,NAMES,OUT,get_model,torch,Path,digest,tifffile,np,archive,c,predict,cosine,spectrum,GROUPS,json
from audit_c36_carrier import transferred
from review_c34_widths import b
from c38_gpu import search,projected
import types


def main():
    models = {i:get_model(i)[1] for j in (1,4) for i in GROUPS[j]}
    for name in NAMES:
        dst=OUT.parent/"exchange"/(name+".json")
        if dst.exists():
            continue
        old=json.loads((OUT/(name+".json")).read_text())["scores"]
        raw=tifffile.imread(ROOT/"raw"/name)
        gt=c.norm_gt_01(tifffile.imread(ROOT/"gt"/name))
        ref=spectrum(gt)
        def score(ft,j):
            return [[cosine(a,b_) for a,b_ in zip(spectrum(predict(models[i],ft)),ref)] for i in GROUPS[j]]
        ks=[]
        def capture(*args,**kwargs):
            r=b._blind_estimate_direction(*args,**kwargs)
            ks.append(r[0])
            return r
        fn=b.sim_demod_generic
        env=dict(fn.__globals__,_blind_estimate_direction=capture)
        v=types.FunctionType(fn.__code__,env,fn.__name__,fn.__defaults__)(raw)
        original=score(np.repeat(v[None],9,axis=0),1)
        assert max(abs(val[0]-old[str(i)]["hf"]) for val,i in zip(original,GROUPS[1]))<.001
        k=search(*projected(raw))
        classic=score(c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=np.array(ks)),4)
        two=score(transferred(raw,k),1)
        native=[[old[str(i)]["hf"],old[str(i)]["sr_frc"]] for i in GROUPS[4]]
        archive(dst,dict(file=name,classic_k=np.array(ks).tolist(),triad_k=k.tolist(),
            classic=[original,classic],triad=[two,native],code=digest(Path(__file__))))
        print(name,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.18)
    main()
