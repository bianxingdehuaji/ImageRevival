"""Exploratory independent C49 calibration check. CPU only, no reconstruction."""
from audit_c46_transfer import K,Y,X,OTF,opt,objects,gaussian_filter,DEST,archive,Path,digest,np
from c38_gpu import projected
from Task4.PI_sLSSIM.c25_demod_stem import _blind_estimate_direction
from audit_c44_bridge import c


def main():
    # Perturb one axis. Include a separate set with common visible low-frequency texture.
    otf=c.build_circular_otf(256,256,cutoff_ratio=.21).astype(float)
    records=[]
    for family in ("grating","texture","curve"):
        for i in range(12):
            d=i%3
            rng=np.random.default_rng(498000+i+100*("grating","texture","curve").index(family))
            obj,_=objects(family,i,rng)
            lp=gaussian_filter(rng.standard_normal(X.shape),1.6)
            lp=(lp-lp.min())/np.ptp(lp)
            ph=rng.uniform(0,2*np.pi,3)
            for visible,target in enumerate([obj,.6*obj+.4*lp]):
                for photons in [300,900]:
                    raw,clean=opt.forward_sim_stack(target,OTF,ph,photons=photons,rng=rng)
                    for noisy,stack in enumerate([clean,raw]):
                        if photons==900 and not noisy:
                            continue
                        dc,ac=projected(stack.reshape(9,128,128).astype("f"))
                        p=(dc[d]-gaussian_filter(dc[d],4))*ac[d]*np.outer(np.hanning(128),np.hanning(128))
                        t=np.arange(128)
                        scores=[]
                        for v in [0,-1,1,-2,2]:
                            k=K[d]*(1+v*.01)
                            ramp=np.exp(-4j*np.pi*(k[0]*t[:,None]+k[1]*t))
                            mag=abs((p*ramp).sum())/(abs(p).sum()+1e-15)
                            ref,_,coh=_blind_estimate_direction(dc[d],ac[d],k,otf,refine_carrier=False)
                            assert np.allclose(k,ref)
                            scores.append([float(mag),float(coh)])
                        records.append(dict(family=family,i=i,visible=visible,photons=photons if noisy else 0,scores=scores))
    for v in range(2):
        for ph in [0,300,900]:
            s=np.array([r["scores"] for r in records if r["photons"]==ph and r["visible"]==v])
            print(v,ph,"unique exact wins",(s[:,0]>s[:,1:].max(1)).sum(0),flush=True)
    archive(DEST/"synthetic_check.json",dict(code=digest(Path(__file__)),radial_percent=[0,-1,1,-2,2],records=records))


if __name__=="__main__":
    main()
