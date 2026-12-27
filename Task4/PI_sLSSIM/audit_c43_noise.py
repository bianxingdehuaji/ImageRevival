"""Fixed new noise draws on the 34 existing BioSR validation fields."""
from run_c39_single import ARCH,MW,S50,SEEDS,adapt,PROJECT_ROOT,get,digest,torch,c,np,Path,tifffile,archive,paired
from report_c34_review import load
from eval_c34_biotisr import predict,cosine
from review_c34_frozen import spectrum
from Task4 import prepare_task4_dataset as prep
import hashlib

FOLDER=ARCH.parent/"c43"


def report():
    data=[load(p) for p in sorted((FOLDER/"fields").glob("*.json"))]
    assert len(data)==len({r["name"] for r in data})==34
    out={"metrics":["PSNR","SSIM","Pearson","HF15","HF22"]}
    for scope,n in [("all",34),("original",16),("extra",18)]+[(s,None) for s in sorted({x["name"].split("_")[0] for x in data})]:
        group=[r for r in data if scope in ("all",r["group"],r["name"].split("_")[0])]
        a=np.array([r["scores"] for r in group])
        assert a.shape==(n or len(group),2,2,3,5)
        v=a[:,:,0]-a[:,:,1]
        out[scope]=dict(means=a.mean((0,1,3)).tolist(),noise_means=v.mean((0,2)).tolist(),effect=paired(v.mean(1)))
    p=FOLDER/"summary.json"
    if p.exists():
        assert load(p)==out
    else:
        archive(p,out)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    models={}
    hashes={}
    for arm in (MW,S50):
        models[arm]=[]
        for seed in SEEDS:
            r=get(arm,seed)
            path=PROJECT_ROOT/r["ckpt_path"]
            m=c.build_model(MW)
            m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model_state_dict"])
            models[arm].append(m.eval().cuda())
            hashes[r["run_id"]]=digest(path)
    base=c.BIOSR4_ROOT/"val"
    subsets=load(ARCH/"split_check.json")["splits"]
    for idx,p in enumerate(sorted((base/"raw").glob("*.tif"))):
        dest=FOLDER/"fields"/(p.name+".json")
        if dest.exists():
            continue
        raw=prep._normalize_stack_01(tifffile.imread(p))
        gt0=tifffile.imread(base/"gt"/p.name)
        sha=hashlib.sha256(gt0.tobytes()).hexdigest()
        assert sha==subsets["val"][p.name]
        gt=c.norm_gt_01(gt0)
        ref=spectrum(gt)
        def score(y):
            return [float(z) for z in c.compute_psnr_ssim(y,gt)]+[float(np.corrcoef(y.ravel(),gt.ravel())[0,1])]+[
                cosine(a,b) for a,b in zip(spectrum(y),ref)]
        scores=[]
        for rep in range(2):
            rg=np.random.default_rng(830000+rep*1000+idx)
            x=prep._to_uint16(prep.synthesize_low_snr_stack(raw,45.,.05,.08,rg))
            f=c.compute_arm_raw_feature("multi_wiener",x)
            scores.append([[score(predict(m,adapt(arm,f))) for m in models[arm]] for arm in (MW,S50)])
        group="original" if sha in subsets["snr_very_low"].values() else "extra"
        archive(dest,dict(name=p.name,idx=idx,group=group,scores=scores,models=hashes,code=digest(Path(__file__))))
        print(idx,p.name,flush=True)
    report()


if __name__=="__main__":
    main()
