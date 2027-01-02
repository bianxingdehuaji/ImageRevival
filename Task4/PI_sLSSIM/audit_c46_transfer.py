"""C46: independent simulated target families. No network training."""
from audit_c44_bridge import opt,torch,c,model,predict,source,load,OUT,DB,digest,archive,Path,np
from audit_c44_mechanism import Capture,private
from audit_c47_frozen import DEST
from scipy.ndimage import gaussian_filter

K=np.asarray(opt.CARRIERS_CYC_PER_HR,dtype=float)
Y,X=np.indices((256,256))-128
R=Y**2+X**2
MASK=R<=60**2
WIN=np.outer(np.hanning(256),np.hanning(256))
OTF=opt.build_sim_otf(256)


def objects(family,i,rng):
    d=i%3
    ang=np.arctan2(*K[d])+np.deg2rad(rng.uniform(-10,10))
    u=Y*np.sin(ang)+X*np.cos(ang)
    v=Y*np.cos(ang)-X*np.sin(ang)
    phase=2*np.pi*rng.uniform(.242,.278)*u+rng.uniform(0,2*np.pi)
    if family=="texture":
        noise=gaussian_filter(rng.normal(size=X.shape),4.)
        phase+=1.6*noise/noise.std()
    if family=="curve":
        phase+=rng.choice([-1,1])*rng.uniform(.0008,.0018)*v**2
    wave=.44*np.exp(-R/(2*rng.uniform(38,56)**2))*np.cos(phase)
    return opt.match_dc_pair(.5+wave,.5-wave,OTF)


def variants(d):
    yield "base",K,0.
    for sign in (-1,1):
        for scale in (1,2):
            r=sign*scale
            k=K.copy()
            k[d]*=1+.01*r
            yield f"radial{r}",k,0.
            theta=np.deg2rad(.5*r)
            k=K.copy()
            k[d]=K[d]@np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            yield f"angle{r}",k,0.
    k=K.copy()
    k[d]*=-1
    yield "flip",k,0.
    yield "phase",K,.25


def feature(raw,k,d,phase):
    probe=Capture()
    env=dict(np=probe)
    if phase:
        def shifted(*args,**kwargs):
            tri=list(c.estimate_triad_carriers_2d(*args,**kwargs))
            z,p,h=tri[d]
            tri[d]=(z,p+phase,h)
            return tri
        env["estimate_triad_carriers_2d"]=shifted
    feat=private(c.compute_aniso_diff_wiener_9ch,**env)(raw,known_carriers_cyc_hr=k)
    return feat,float(probe.weight[d]/probe.weight.sum())


def simulate(models,family,i):
    rng=np.random.default_rng(460900+i+100*["grating","texture","curve"].index(family))
    d=i%3
    x,y=objects(family,i,rng)
    ph=rng.uniform(0,2*np.pi,3)
    energy=(x-y)**2*MASK
    energy/=energy.sum()
    records=[]
    for photons in (300,900):
        raw,dc=[],[]
        for obj in (x,y):
            shot,clean=opt.forward_sim_stack(obj,OTF,ph,photons=photons,rng=rng)
            raw.append(shot.reshape(9,128,128).astype("f"))
            dc.append(clean.mean(1))
        leak=float(np.linalg.norm(dc[0]-dc[1])/np.linalg.norm(dc[0]))
        assert leak<1e-6
        for tag,k,phase in variants(d):
            dk=k[d]-K[d]
            ramp=np.exp(2j*np.pi*(Y*dk[0]+X*dk[1]))
            ft,w=zip(*(feature(r,k,d,phase) for r in raw))
            metrics=[opt.fit_free_score(predict(m,ft[0]),predict(m,ft[1]),x,y,MASK) for m in models]
            win=float(abs((WIN*ramp).sum())/WIN.sum())
            # Target-weighted overlap of the spectrum with its shifted copy (Parseval).
            ov=float(abs((energy*ramp).sum())/energy.sum())
            records.append(dict(photons=photons,tag=tag,leak=leak,dk=float(np.linalg.norm(dk)),
                                window=win,overlap=ov,share=float(np.mean(w)),seeds=metrics))
    return records


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    manifest=load(OUT/"manifest.json")
    assert digest(DB)==manifest["db"]
    runs=manifest["runs"]["Aniso"]
    assert all(digest(source(i)[1])==manifest["models"][str(i)]["sha"] for i in runs)
    models=[model(i) for i in runs]
    for family in ("grating","texture","curve"):
        for i in range(12):
            p=DEST/"simulation"/f"{family}_{i:02}.json"
            if p.exists():
                assert load(p)["code"]==digest(Path(__file__))
                continue
            archive(p,dict(family=family,i=i,code=digest(Path(__file__)),rows=simulate(models,family,i)))
            print(p.name,flush=True)


if __name__=="__main__":
    main()
