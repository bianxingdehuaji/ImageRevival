"""Post hoc paired phase response contrasts. Both bands, by morphology."""
from report_c34_review import ARCH,load,paired,np
from review_c34_frozen import archive

A=ARCH.parent


def report():
    out={}
    for name,lev,n in [("Microtubules","04",8),("Microtubules","02",44),("CCPs","02",12),("Lysosomes","02",12)]:
        filenames=sorted(p.name for p in (A/"c41/fields").glob(name+"*"+lev+".tif.json"))
        assert len(filenames)==n
        records=[[load(A/m/"fields"/f) for m in ("c41","c42/two","c42/mw")] for f in filenames]
        assert all(len({r["source"] for r in row})==1 for row in records)
        def scores(mode):
            return np.array([[r["scores"][mode] for r in row] for row in records])
        orig=scores("original")
        part={}
        for key in ("original","reverse","dc","cycle","compensate"):
            v=orig if key=="original" else orig-scores(key)
            part[key]=dict(aniso_two=paired(v[:,0]-v[:,1]),aniso_mw=paired(v[:,0]-v[:,2]),
                           aniso=paired(v[:,0]),two=paired(v[:,1]),mw=paired(v[:,2]))
        out[name+lev]=part
    dest=A/"c42/paired.json"
    if dest.exists():
        assert load(dest)==out
    else:
        archive(dest,out)


if __name__=="__main__":
    report()
