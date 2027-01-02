"""C53 instrument transfer. Outputs are proxy agreement and reference-free sensitivity."""
from bsim_c53_data import D,DATA,ZIP,series,array,zipfile
from audit_c54_response import frozen,two,GROUPS
from audit_c36_hifi import disambiguate
from run_c50_classic import classic,private
from audit_c44_bridge import (torch,load,archive,digest,spectrum,cosine,predict,b,c,np,tifffile,Path)
import sys


def sign(raw,freq_xy):
    k=np.array(freq_xy)[:,::-1]*.065/2
    params=[(np.rad2deg(np.arctan2(y,x)),np.hypot(y,x)*512) for y,x in k]
    return disambiguate(raw,params)


def carriers(raw,key,meta):
    params=load(D/"params"/(key+".tif.json"))
    ks={"classic":classic(raw)}
    peaks={}
    for tag,label in (("default","hifi"),("adapted","adapted")):
        ks[label],peaks[label]=disambiguate(raw,params[tag])
    ks["author"],peaks["author"]=sign(raw,meta["frqs"])
    guess,peaks["guess"]=sign(raw,meta["guess"])
    local=[]
    def capture(*args,**kwargs):
        r=b._blind_estimate_direction(*args,**kwargs)
        local.append(r[0])
        return r
    private(b.sim_demod_generic,_blind_estimate_direction=capture,
            DEFAULT_CARRIERS_CYC_PER_HR=guess)(raw)
    ks["local"]=np.array(local)
    ks["signed"]=np.asarray(meta["frqs"])[:,::-1]*.065/2
    assert all(k.shape==(3,2) and np.isfinite(k).all() for k in ks.values())
    return ks,peaks


def bands(a,b_):
    return [cosine(u,v) for u,v in zip(a,b_)]


@torch.inference_mode()
def main(shard,total):
    models=frozen()
    inputs=load(D/"inputs.json")
    with zipfile.ZipFile(ZIP) as z:
        for ix,(key,meta) in enumerate(inputs.items()):
            if ix%total!=shard:
                continue
            p=D/"fields"/(key+".json")
            if p.exists():
                assert load(p)["code"]==digest(Path(__file__))
                continue
            rawfile=DATA/"raw"/(key+".tif")
            assert digest(rawfile)==meta["sha256"]
            raw=tifffile.imread(rawfile)
            ks,peaks=carriers(raw,key,meta)
            refs={}
            for label,folder in [("wiener","sim_sr"),("fista","sim_sr_fista")]:
                ref=array(z,meta["prefix"]+"/"+folder)[0,meta["time"],0,0]
                assert ref.shape==(512,512) and ref.std()>0
                refs[label]=spectrum(ref.astype("f"))
            scores={}
            base={}
            for tag,k in ks.items():
                feats={"Two":two(raw,k,0,0),"Aniso":c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k)}
                feats["C50"]=feats["Aniso"]
                scores[tag]={}
                for m,nets in models.items():
                    out=[]
                    for i,net in enumerate(nets):
                        pred=predict(net,feats[m])
                        assert np.isfinite(pred).all() and pred.std()>0
                        sp=spectrum(pred)
                        if tag=="classic":
                            base[m,i]=pred
                        cor=float(np.corrcoef(base[m,i].ravel(),pred.ravel())[0,1])
                        out.append(dict(**{label:bands(sp,r) for label,r in refs.items()},
                                       output_corr=cor,output_band_corr=bands(sp,spectrum(base[m,i]))))
                    scores[tag][m]=out
            archive(p,dict(key=key,runs=GROUPS,code=digest(Path(__file__)),sha=meta["sha256"],
                    k={m:v.tolist() for m,v in ks.items()},peaks=peaks,
                    ref_corr=bands(*refs.values()),scores=scores))
            print(key,flush=True)


if __name__=="__main__":
    main(*map(int,sys.argv[1:]))
