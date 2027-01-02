"""Complete missing native stress cells, read-only with respect to the DB."""
from audit_c44_bridge import (GROUP,OUT,AR,model,torch,source,load,archive,field,
                              features,c,digest,Path,DB)
from run_c50_classic import classic,private
import sys

D=AR/"plan_c_R221"
RUNS=dict(GROUP,C50=[219,221,220])


@torch.inference_mode()
def main(slot,n):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    assert torch.cuda.is_bf16_supported()
    known={int(i):r["sha"] for i,r in load(OUT/"manifest.json")["models"].items()}
    for pair in load(AR/"c50_classic_aniso/three_seed_summary.json")["pairs"]:
        w=pair["weights"][1]
        known[w["run"]]=w["sha256"]
    assert all(digest(source(i)[1])==known[i] for ids in RUNS.values() for i in ids)
    nets={k:[model(i) for i in ids] for k,ids in RUNS.items()}
    code=digest(Path(__file__))
    for split in ("snr_very_low","snr_low","mie_scattering","zernike_aberration"):
        folder=c.STRESS_ROOT/split
        paths=sorted((folder/"raw").glob("*.tif"))
        assert len(paths)==16
        for p in paths[slot::n]:
            dest=D/split/(p.name+".json")
            if dest.exists():
                assert load(dest)["code"]==code
                continue
            def make(raw,k):
                if split!="snr_very_low":
                    yield from features(raw,k)
                yield "C50",c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=classic(raw))
            r=private(field,features=make)(nets,folder,p.name,None)
            if split=="snr_very_low":
                ref=load(OUT/"stress"/dest.name)
                assert all(r[k]==ref[k] for k in ("raw","gt","file"))
                r["scores"]["original"].update(ref["scores"]["original"])
                r["reused"]=digest(OUT/"stress"/dest.name)
            archive(dest,dict(r,code=code,runs=RUNS))
            print(split,p.name,flush=True)


if __name__=="__main__":
    main(*map(int,sys.argv[1:]))
