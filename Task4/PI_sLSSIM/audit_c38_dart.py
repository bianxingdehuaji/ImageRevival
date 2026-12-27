"""CCP adapter after primary C38 analyses. No available lysosome checkpoint."""
from audit_c35_dart import dart,estimate,c,np,torch,ARCH,digest,Path,archive,tifffile,spectrum,corr,cosine
from Task4.prepare_c38_external import ROOT


def main():
    m,ck=dart.load_dart("CCPs")
    files=sorted((ROOT/"raw").glob("CCPs*.tif"))
    assert len(files)==12
    for p in files:
        dst=ARCH.parent/"c38/dart"/(p.name+".json")
        if dst.exists():
            continue
        raw=tifffile.imread(p)
        x=raw.astype("f")
        pred=dart.infer(m,(x-x.min())/np.ptp(x),estimate(raw))
        gt=c.norm_gt_01(tifffile.imread(ROOT/"gt"/p.name))
        scores=[corr(pred,gt)]+[cosine(a,b) for a,b in zip(spectrum(pred),spectrum(gt))]
        assert np.isfinite(scores).all()
        archive(dst,dict(file=p.name,code=digest(Path(__file__)),sha=digest(ck),scores=scores))
        print(p.name,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.2)
    main()
