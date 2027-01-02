"""Read uncompressed Zarr v2 arrays in the verified HeLa ZIP, without extraction."""
import itertools,json,hashlib,sys,zipfile
from pathlib import Path
import numpy as np
import tifffile

PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
from Task4.prepare_bsim import DATA,ZIP,MD5
D=PROJECT_ROOT/"output/Task4/PI_sLSSIM/archive_records/c53_bsim"


def read(z,p):
    return json.loads(z.read(p))


def array(z,p):
    m=read(z,p+"/.zarray")
    assert m["compressor"] is None and not m["filters"] and m["order"]=="C"
    x=np.empty(m["shape"],dtype=m["dtype"])
    for idx in itertools.product(*(range(n//b) for n,b in zip(x.shape,m["chunks"]))):
        sl=tuple(slice(i*b,(i+1)*b) for i,b in zip(idx,m["chunks"]))
        assert all(n%b==0 for n,b in zip(x.shape,m["chunks"]))
        x[sl]=np.frombuffer(z.read(p+"/"+ ".".join(map(str,idx))),dtype=x.dtype).reshape(m["chunks"])
    assert np.isfinite(x).all()
    return x


def series(z):
    roots=sorted(f[:-8] for f in z.namelist() if f.endswith("635nm_sim_results.zarr/.zattrs"))
    assert roots
    for prefix in roots:
        name=prefix.split("_dset=")[1].split("/")[0]
        attrs=read(z,prefix+"/.zattrs")
        assert attrs["axes_names"][-4:]==["angles","phases","y","x"]
        assert attrs["dx"]==attrs["dy"]==.065 and attrs["na"]==1.3 and attrs["wavelength"]==.68
        raw=array(z,prefix+"/imgs_raw")
        assert raw.shape[:4]==(1,2,1,1) and raw.shape[-4:]==(3,3,256,256)
        yield name,prefix,attrs,raw.reshape(2,9,256,256)


def prepare():
    with ZIP.open("rb") as f:
        assert hashlib.file_digest(f,"md5").hexdigest()==MD5
    result={}
    (DATA/"raw").mkdir(exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        for name,prefix,attrs,raw in series(z):
            folder=prefix.split("/")[0]+"/sim_odt.zarr/cam1/"+name
            layout=read(z,folder+"/.zarray")
            assert layout["chunks"]==[1]*5+[2048,2048] and layout["compressor"] is None
            y,Y,x,X=attrs["roi"]
            for t,stack in enumerate(raw):
                key=f"{name}_t{t}"
                camera=np.stack([np.frombuffer(z.read(folder+f"/0.{t}.0.0.{q}.0.0"),
                                   dtype=layout["dtype"]).reshape(2048,2048)[y:Y,x:X] for q in range(9)])
                assert np.array_equal(camera,stack), (key,float(abs(camera-stack).max()))
                dest=DATA/"raw"/(key+".tif")
                if not dest.exists():
                    tifffile.imwrite(dest,camera,photometric="minisblack",metadata=None)
                assert np.array_equal(tifffile.imread(dest),stack)
                result[key]=dict(prefix=prefix,roi=attrs["roi"],time=t,shape=list(stack.shape),
                    sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                    camera_match=True,minimum=float(stack.min()),mean=float(stack.mean()),maximum=float(stack.max()),
                    phases=attrs["phases"],frqs=attrs["frqs"],guess=attrs["frqs_guess"])
                print(key,attrs["roi"],float(stack.mean()))
    assert len({v["sha256"] for v in result.values()})==len(result)
    path=D/"inputs.json"
    if path.exists():
        assert json.loads(path.read_text())==result
    else:
        path.write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    prepare()
