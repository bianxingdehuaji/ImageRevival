"""C61 native validation completion and C60 high-band check with the original evaluation code."""
from audit_plan_c61 import D,RUNS,private,digest,Path,source,model,load,torch,OUT,c,archive,AR,field,classic
from audit_c44_bridge import spectrum,cosine,np
from audit_filaments import ev
from audit_plan_c59 import DB,DATA,sqlite3


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    code=digest(Path(__file__))
    runs={r["run_id"]:r for r in load(D/"runs.json")["SIM"]["runs"]}
    db=sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)
    names=sorted(p.name for p in (DATA/"val/raw").glob("*.tif"))
    assert len(names)==16
    for i in RUNS["C50"]:
        assert digest(source(i)[1])==runs[i]["sha256"]
    nets={"C50":[model(i) for i in RUNS["C50"]]}
    def make(raw,k):
        yield "C50",c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=classic(raw))
    for name in names:
        dest=D/"val"/(name+".json")
        if dest.exists():
            assert load(dest)["code"]==code
            continue
        r=private(field,features=make)(nets,c.BIOSR4_ROOT/"val",name,None)
        ref=load(OUT/"val"/dest.name)
        assert all(r[k]==ref[k] for k in ("raw","gt","file"))
        r["scores"]["original"].update(ref["scores"]["original"])
        archive(dest,dict(r,code=code,runs=RUNS,reused=digest(OUT/"val"/dest.name)))
        print(name,flush=True)
    del nets
    for group,ids in load(D/"early.json")["groups"].items():
        dest=D/"bands"/(group+".json")
        if dest.exists():
            assert load(dest)["code"]==code
            continue
        results={}
        for i in ids:
            p=source(i)[1]
            assert digest(p)==runs[i]["sha256"]
            m,cfg=ev.load_entry_model(p,torch.device("cuda"))
            scores=[]
            for name in names:
                gt=ev.load_grayscale_2d(DATA/"val/gt"/name)
                raw=ev.align_raw_stack_to_size(ev.load_raw_sim_stack(DATA/"val/raw"/name,expected_frames=9),*gt.shape)
                pred=ev.infer_tiled_raised_cosine(m,raw,device=torch.device("cuda"),psf_sigma_px=cfg["psf_sigma"],
                                                input_mode=cfg["input_mode"],frame_equalize=cfg["frame_equalize"])
                ps=float(ev.psnr(gt,pred,data_range=1.))
                historical=db.execute("select model_psnr from sim_metrics where run_id=? and sample_name=? and eval_split='val'",(i,name)).fetchone()[0]
                scores.append([ps,ps-historical,*[cosine(u,v) for u,v in zip(spectrum(pred),spectrum(gt))]])
            results[str(i)]=scores
            print(group,i,float(abs(np.array(scores)[:,1]).max()),flush=True)
            del m
        archive(dest,dict(code=code,files=names,scores=results))


if __name__=="__main__":
    main()
