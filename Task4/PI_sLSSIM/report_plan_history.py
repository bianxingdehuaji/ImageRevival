"""Reanalyse historical seed-matched controls and field uncertainties. No retraining."""
from audit_plan_c59 import D,PROJECT_ROOT,DATA,DB,save,json,np,sqlite3,tifffile,sha
from scipy.stats import rankdata,binomtest
from scipy.ndimage import gaussian_filter
import itertools

AR=D.parent
SPLITS=("val","snr_low","snr_very_low","mie_scattering","zernike_aberration")
NAMES=sorted(p.name for p in (DATA/"val/raw").glob("*.tif"))


def rows(db,i,split,cols):
    r=db.execute(f"select sample_name,{cols} from sim_metrics where run_id=? and eval_split=? order by sample_name",(i,split)).fetchall()
    assert [x[0] for x in r]==NAMES,(i,split)
    a=np.asarray([x[1:] for x in r],float)
    assert np.isfinite(a).all()
    return a


def stat(x):
    n=len(x)
    rng=np.random.default_rng(42)
    m=x.mean()
    lo,hi=np.quantile(x[rng.integers(n,size=(10000,n))].mean(1),[.025,.975])
    loo=(x.sum()-x)/(n-1)
    wins=int((x>0).sum())
    nz=int((x!=0).sum())
    return dict(mean=float(m),ci=[float(lo),float(hi)],loo=[float(loo.min()),float(loo.max())],wins=wins,n=n,
                sign_p=binomtest(wins,nz).pvalue if nz else 1.)


def holm(mapping):
    floor=0.
    for i,v in enumerate(sorted(mapping.values(),key=lambda x:x["sign_p"])):
        floor=max(floor,min(1.,(len(mapping)-i)*v["sign_p"]))
        v["holm"]=floor


def early(db):
    groups=dict(L1=[17,94,100],block=[92,96,102],shuffle=[93,97,103],pixel=[84,95,101],
                P2=[26,114,119],P5=[29,112,117],P7=[31,113,118],Hess=[20,115,120],Sparse=[21,116,121])
    cols="model_psnr,model_ssim,model_fwhm_px,gt_fwhm_px,squirrel_rse"
    out=dict(groups=groups,columns=cols,scenarios={})
    tests={}
    for split in SPLITS:
        mats={k:np.stack([rows(db,i,split,cols) for i in ids]) for k,ids in groups.items()}
        rec=out["scenarios"][split]=dict(means={k:x.mean((0,1)).tolist() for k,x in mats.items()},contrasts={})
        for u,v in [(k,"L1") for k in groups if k!="L1"]+[("P7","P5"),("P5","P2"),("block","shuffle")]:
            x,y=mats[u],mats[v]
            assert np.allclose(x[:,:,3],y[:,:,3])
            gap=(x-y).mean(0)
            tag=u+"-"+v
            test=stat(gap[:,0])
            tests[split+tag]=test
            rec["contrasts"][tag]=dict(psnr=test,seeds=(x-y).mean(1)[:,0].tolist(),
                ssim=float(gap[:,1].mean()),rse=float(gap[:,4].mean()),
                width_error=float((abs(x[:,:,2]-x[:,:,3])-abs(y[:,:,2]-y[:,:,3])).mean()))
    holm(tests)
    save("early",out)


def uncertainty(db):
    # Two cheap scores, larger implies predicted risk: weak modulation and low mean.
    proxies=[]
    for name in NAMES:
        x=tifffile.imread(DATA/"val/raw"/name).astype(float).reshape(3,3,-1)
        dc=x.mean(1)
        proxies.append([-x.mean(),-np.sqrt(((x-dc[:,None])**2).mean()/(dc**2).mean())])
    out={}
    for run in (8,9,10,11,14,15):
        x=rows(db,run,"val","fg_aleau,fg_episu,model_nrmse,model_psnr")
        rec=out[str(run)]={}
        for key,risk in zip(("Alea","Epis","dim","weak_mod"),np.column_stack((x[:,:2],proxies)).T):
            result={}
            for label,err in [("nrmse",x[:,2]),("negative_psnr",-x[:,3])]:
                pair=np.stack([risk,err])
                ranks=rankdata(pair,axis=1)
                within=rankdata(pair.reshape(2,2,8),axis=2).reshape(2,16)
                result[label]=dict(rho=float(np.corrcoef(ranks)[0,1]),
                  within=float(np.corrcoef(within)[0,1]),
                  top4=len(set(err.argsort()[-4:])&set(risk.argsort()[-4:])))
            rec[key]=result
    save("uncertainty",dict(runs=out,fields=NAMES,raw_proxies=proxies))


def core():
    def load(p):
        return json.loads(p.read_text(encoding="utf8"))
    rows=[load(f) for f in sorted((AR/"c46_49_pilot/real").glob("*.json"))]
    tests={}
    structure={}
    for key in ("C20","CCPs","Lysosomes","BioSR_MT"):
        records=[r for r in rows if r["split"]==key]
        assert len(records)==len({r["file"] for r in records})==dict(C20=44,CCPs=12,Lysosomes=12,BioSR_MT=8)[key]
        for arm in ("Aniso","Full_MW","MW_no_hf"):
            mat=np.array([[[r["scores"][s][m] for m in ("Two",arm)] for s in ("classic","hifi")] for r in records])
            gap=(mat[:,:,1]-mat[:,:,0]).mean(2)
            for j in (0,1):
                structure[f"{key}_{arm}_{j}"]=stat(gap[:,1,j]-gap[:,0,j])
    holm(structure)
    tests["C45"]=structure["C20_Aniso_0"].copy()
    records=[r for r in rows if r["split"]=="C20"]
    base=AR/"c50_classic_aniso"
    x=np.array([[[load(d/"external"/(r["file"]+".json"))[s] for s in ("classic","hifi")]
                 for d in (base,base/"s123",base/"s2026")] for r in records]).mean(1)
    for j in (0,1):
        tests["C50_"+str(j)]=stat(np.diff(np.diff(x[:,:,:,j],axis=1),axis=2).ravel())
    fields=sorted((AR/"c52_cross/fields").glob("*.json"))
    assert len(fields)==34
    x=np.array([[load(p)["scores"][s] for s in ("classic","triad")] for p in fields])[:,:,:,:,0].mean(3)
    tests["C52"]=stat((x[:,0,1]-x[:,0,0])-(x[:,1,1]-x[:,1,0]))
    tests["native"]=stat(x[:,0,1]-x[:,1,0])
    holm(tests)
    save("influence",dict(core=tests,structural=structure))


if __name__=="__main__":
    db=sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)
    early(db)
    uncertainty(db)
    core()
