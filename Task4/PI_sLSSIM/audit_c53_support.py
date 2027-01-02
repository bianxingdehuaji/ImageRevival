"""Exploratory physical passband check on exactly the C53 carriers."""
from audit_c53_bsim import (D,DATA,ZIP,zipfile,array,frozen,torch,load,archive,digest,cosine,
                             predict,c,np,tifffile,Path,two)
from scipy import fft

F=fft.fftfreq(512)
Y,X=np.meshgrid(F,F,indexing="ij")
R=np.hypot(X,Y)
WIN=np.outer(np.hanning(512),np.hanning(512)).astype("f")
FC=2*1.3/.68*.065/2
ANN=(R>=.13)&(R<=.20)


def spectrum(x):
    return fft.fft2((x-x.mean())*WIN)


@torch.inference_mode()
def main():
    models=frozen()
    with zipfile.ZipFile(ZIP) as z:
        for key,meta in load(D/"inputs.json").items():
            dest=D/"support"/(key+".json")
            if dest.exists():
                assert load(dest)["code"]==digest(Path(__file__))
                continue
            src=D/"fields"/dest.name
            primary=load(src)
            k0=primary["k"]["signed"]
            reachable=R<=FC
            for ky,kx in k0:
                for sign in [-1,1]:
                    reachable |= np.hypot(Y-sign*ky,X-sign*kx)<=FC
            masks=[ANN,ANN&reachable,(R>=.15)&(R<=.30),(R>=.22)&(R<=.34)]
            rawfile=DATA/"raw"/(key+".tif")
            assert digest(rawfile)==primary["sha"]
            raw=tifffile.imread(rawfile)
            refs={}
            power={}
            for label,folder in [("wiener","sim_sr"),("fista","sim_sr_fista")]:
                ref=array(z,meta["prefix"]+"/"+folder)[0,meta["time"],0,0].astype("f")
                s=spectrum(ref)
                refs[label]=[s[m] for m in masks]
                power[label]=[float((abs(s[m&reachable])**2).sum()/(abs(s[m])**2).sum()) for m in masks]
            scores={}
            err=0.
            for tag,ks in primary["k"].items():
                k=np.asarray(ks)
                feats={"Two":two(raw,k,0,0),"Aniso":c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k)}
                feats["C50"]=feats["Aniso"]
                scores[tag]={}
                for m,nets in models.items():
                    scores[tag][m]=[]
                    for i,net in enumerate(nets):
                        pred=predict(net,feats[m])
                        s=spectrum(pred)
                        row={}
                        for label,ref in refs.items():
                            vals=[cosine(s[mask],v) for mask,v in zip(masks,ref)]
                            err=max(err,float(np.max(abs(np.array(vals[2:])-primary["scores"][tag][m][i][label]))))
                            row[label]=vals[:2]
                        scores[tag][m].append(row)
            archive(dest,dict(key=key,code=digest(Path(__file__)),source=digest(src),max_replay_error=err,
                cutoff=FC,coverage=[float(reachable[m].mean()) for m in masks],power=power,scores=scores))
            print(key,err,flush=True)


if __name__=="__main__":
    main()
