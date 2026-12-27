"""Numerical, not performance, controls for the C37 pairs and one C20 sentinel."""
from audit_c44_bridge import (features,opt,ROOT,OUT,AR,load,digest,init,archive,torch,predict,
                               np,tifffile,zlib,Path)


@torch.inference_mode()
def main():
    mods=init()
    otf=opt.build_sim_otf(256)
    def check(raw,k):
        v=raw.reshape(3,3,*raw.shape[-2:])
        stacks=[v,v[:,[1,2,0]],v[:,[0,2,1]]]
        ac=[(u*np.exp(-2j*np.pi*np.arange(3)/3)[None,:,None,None]).mean(1) for u in stacks]
        delta=[np.max(abs(ac[1]-np.exp(2j*np.pi/3)*ac[0])),np.max(abs(ac[2]-ac[0].conj()))]
        result={"algebra":list(map(float,delta))}
        for (key,a),(_,b),(_,c) in zip(*(features(u.reshape(raw.shape),q) for u,q in zip(stacks,[k,k,-k]))):
            vals=[]
            for m in mods[key]:
                ref=predict(m,a)
                vals.append([float(np.mean((predict(m,f)-ref)**2)**.5) for f in [b,c]])
            result[key]=vals
        return result
    result={}
    for suite,fn in [("same_orient_phase_shift",opt.make_same_orient_phase_pair),("off_axis_angle",opt.make_off_axis_pair)]:
        cases=[]
        for i in range(12):
            rng=np.random.default_rng(zlib.crc32(f"c34_{suite}_{i}_900".encode()))
            ph=rng.uniform(0,2*np.pi,3)
            cases.append([check(opt.forward_sim_stack(x,otf,ph,photons=900.,rng=rng)[0].reshape(9,128,128).astype("f"),
                                opt.CARRIERS_CYC_PER_HR) for x in fn(i,otf)[:2]])
        result[suite]=cases
        print(suite)
    name="Microtubules_Cell_002_level_02.tif"
    k=np.array(load(AR/"c36/hifi_transfer"/(name+".json"))["k"])
    result[name]=check(tifffile.imread(ROOT/"raw"/name),k)
    archive(OUT/"symmetry.json",dict(code=digest(Path(__file__)),rows=result))


if __name__=="__main__":
    if not (OUT/"symmetry.json").exists():
        main()
