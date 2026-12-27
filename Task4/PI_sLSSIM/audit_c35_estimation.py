"""Fixed estimates against C34 carrier truth, retaining sign."""
from review_c34_widths import ARCH,np,Path,digest,archive
from review_c34_frozen import opt,zlib
from c38_gpu import projected,search
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT/"Task5"))
import pca_adapter


def run():
    rows=[]
    otf=opt.build_sim_otf(256)
    for suite in ("same_orient_phase_shift","off_axis_angle","phase_order_corrupted"):
        for idx in range(12):
            seed = zlib.crc32(f"c34_{suite}_{idx}_900".encode())
            rng = np.random.default_rng(seed)
            ph = rng.uniform(0,2*np.pi,3)
            if suite.startswith("same"):
                x,y,_ = opt.make_same_orient_phase_pair(idx,otf)
            elif suite.startswith("off"):
                x,y,_ = opt.make_off_axis_pair(idx,otf)
            else:
                x,y,_,_ = opt.make_family_a_oob_pair(idx)
                x,y = opt.match_dc_pair(x,y,otf)
            for j,obj in enumerate((x,y)):
                raw = opt.forward_sim_stack(obj,otf,ph,photons=900.,rng=rng)[0].reshape(9,128,128).astype("f")
                dc,ac = projected(raw)
                for mode,k in [("half",search(dc,ac)),("signed",search(dc,ac,True)),
                               ("rank1",np.stack([pca_adapter.rank_one_k(v) for v in ac]))]:
                    err=np.linalg.norm(k-opt.CARRIERS_CYC_PER_HR,axis=1)*256
                    rev=np.linalg.norm(k+opt.CARRIERS_CYC_PER_HR,axis=1)*256
                    rows.append(dict(suite=suite,index=idx,obj=j,mode=mode,k=k.tolist(),
                        signed=err.tolist(),unsigned=np.minimum(err,rev).tolist()))
    archive(ARCH.parent/"c35"/"estimation.json",dict(code=digest(Path(__file__)),
        pca=digest(Path(pca_adapter.__file__)),truth=opt.CARRIERS_CYC_PER_HR.tolist(),rows=rows))


if __name__=="__main__":
    run()
