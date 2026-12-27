"""C44 frozen replay. One shard per process, no DB writer."""
from review_c34_frozen import (b,c,source,digest,archive,model,opt,ROOT,PROJECT_ROOT,
                               spectrum,predict,cosine,np,torch,tifffile,zlib,Path,json,ARCH)
from audit_c36_carrier import transferred
from eval_c34_biotisr import w,HOLDOUT,filename
from Task4.prepare_c38_external import ROOT as EXTRA
from report_c34_review import load
import sys

AR=ARCH.parent
OUT=AR/"c44_oe_bridge"
DB=PROJECT_ROOT/"db/sim_experiments.db"
GROUP=dict(Full9=[136,152,153],Two=[138,141,142],Full_MW=[199,200,211],
           MW_no_hf=[167,192,196],Aniso=[173,195,197])
MODES=["original","reverse","dc"]


def init():
    torch.backends.cudnn.benchmark=True
    torch.set_num_threads(1)
    assert torch.cuda.is_bf16_supported()
    info=dict(db=digest(DB),runs=GROUP,seeds=[42,123,2026],models={},code=digest(Path(__file__)),
              torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    models={}
    for key,runs in GROUP.items():
        models[key]=[]
        for rid,seed in zip(runs,info["seeds"]):
            name,path=source(rid)
            state=torch.load(path,weights_only=True,map_location="cpu")
            assert state["seed"]==seed
            m=model(rid)
            assert all(torch.isfinite(p).all() for p in m.parameters())
            models[key].append(m)
            info["models"][str(rid)]=dict(name=name,seed=seed,arm=state["arm"],sha=digest(path),
                                         path=path.relative_to(PROJECT_ROOT).as_posix())
    path=OUT/"manifest.json"
    if path.exists():
        assert info==load(path)
    else:
        archive(path,info)
    return models


def transform(raw,mode):
    stack=raw.reshape(3,3,*raw.shape[-2:])
    if mode=="dc":
        return np.repeat(stack.mean(1,keepdims=True),3,1).reshape(raw.shape)
    if mode=="reverse":
        return stack[:,[0,2,1]].reshape(raw.shape)
    return raw


def features(raw,k):
    yield "Full9",b.compute_arm_hr_feature("full9",raw)
    yield "Two",transferred(raw,k) if k is not None else np.repeat(b.sim_demod_generic(raw)[None],9,0)
    mw=c.compute_multi_wiener_9ch(raw,known_carriers_cyc_hr=k)
    yield "Full_MW",mw
    yield "MW_no_hf",c.adapt_feature_for_arm("mw_no_hf_retrain",mw)
    yield "Aniso",c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k)


def fields():
    for split,folder,n in [("stress",c.STRESS_ROOT/"snr_very_low",16),("val",c.BIOSR4_ROOT/"val",34)]:
        paths=sorted((folder/"raw").glob("*.tif"))
        assert len(paths)==n
        for p in paths:
            yield split,folder,p.name,None
    cases=sorted((AR/"c36/hifi_transfer").glob("*.tif.json"))
    assert len(cases)==76
    mt=set()
    for p in cases:
        name=load(p)["file"]
        if name.endswith("04.tif"):
            split,folder="BioSR_MT",c.BIOSR4_ROOT/"val"
        elif name.startswith("Micro"):
            split,folder="C20",ROOT
            mt.add(name)
        else:
            split,folder=name.split("_")[0],EXTRA
        yield split,folder,name,p
    assert mt=={filename(i) for i in HOLDOUT}


def field(models,folder,name,p):
    raw=tifffile.imread(folder/"raw"/name)
    gt=c.norm_gt_01(tifffile.imread(folder/"gt"/name))
    ref=spectrum(gt)
    if p is None:
        wf=c.align_raw_stack_to_size(c.norm_raw_01(raw),*gt.shape).mean(0)
    def score(pred):
        hf=[float(cosine(x,y)) for x,y in zip(spectrum(pred),ref)]
        if p is not None:
            return hf
        rse=w.compute_squirrel_rse_and_r2(pred,wf,psf_sigma_px=2.)[0]
        return [float(x) for x in (*c.compute_psnr_ssim(pred,gt),np.corrcoef(pred.ravel(),gt.ravel())[0,1],*hf,rse)]
    k=np.array(load(p)["k"]) if p else None
    scores={}
    for mode in (MODES if p else ["original"]):
        scores[mode]={key:[score(predict(m,f)) for m in models[key]] for key,f in features(transform(raw,mode),k)}
    return dict(file=name,raw=digest(folder/"raw"/name),gt=digest(folder/"gt"/name),
                source=digest(p) if p else None,scores=scores)


def simulation(models,suite,i):
    otf=opt.build_sim_otf(256)
    rg=np.random.default_rng(zlib.crc32(f"c34_{suite}_{i}_900".encode()))
    ph=rg.uniform(0,2*np.pi,3)
    x,y,mask=(opt.make_same_orient_phase_pair if suite.startswith("same") else opt.make_off_axis_pair)(i,otf)
    raw,dc=[],[]
    for obj in (x,y):
        shot,clean=opt.forward_sim_stack(obj,otf,ph,photons=900.,rng=rg)
        raw.append(shot.reshape(9,128,128))
        dc.append(clean.mean(1))
    scores={}
    for mode in MODES:
        scores[mode]={}
        for (key,a),(key2,bf) in zip(*(features(transform(z,mode).astype("f"),opt.CARRIERS_CYC_PER_HR) for z in raw)):
            assert key==key2
            scores[mode][key]=[opt.fit_free_score(predict(m,a),predict(m,bf),x,y,mask) for m in models[key]]
    return dict(idx=i,suite=suite,dc=float(np.linalg.norm(dc[0]-dc[1])/np.linalg.norm(dc[0])),scores=scores)


@torch.inference_mode()
def main(shard,total):
    mods=init()
    stamp=digest(OUT/"manifest.json")
    def run(path,fn,*args):
        if path.exists():
            assert load(path)["stamp"]==stamp
            return
        archive(path,dict(stamp=stamp,**fn(mods,*args)))
        print(path.parent.name,path.name,flush=True)
    for suite in ("same_orient_phase_shift","off_axis_angle"):
        for i in range(shard,12,total):
            run(OUT/suite/f"{i:02}.json",simulation,suite,i)
    for idx,(split,folder,name,p) in enumerate(fields()):
        if idx%total==shard:
            run(OUT/split/(name+".json"),field,folder,name,p)
    assert load(OUT/"manifest.json")["db"]==digest(DB)


if __name__=="__main__":
    main(*map(int,sys.argv[1:]))
