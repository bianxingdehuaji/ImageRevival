"""Read only time point 1 of fixed C38 BioTISR samples via HTTP range requests."""
from pathlib import Path
import struct,io,zlib,zipfile,hashlib,subprocess,time
import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT/"datasets/Task4/external_c38"
SOURCES = {"CCPs":13214200227,"Lysosomes":13835109384}
CELLS = tuple(range(1,46,4))


def fetch(url,start,n):
    for j in range(4):
        try:
            data = subprocess.check_output(["curl.exe","-fLsS","--max-filesize",str(n),
                "--max-time","100","--range",f"{start}-{start+n-1}",url])
            if len(data)!=n:
                raise ValueError("Short range")
            return data
        except (ValueError,subprocess.CalledProcessError):
            if j==3:
                raise
            time.sleep(5*(j+1))


def acquire(kind):
    size = SOURCES[kind]
    url = f"https://zenodo.org/records/13843670/files/BioTISR_{kind}.zip"
    tail = 262144
    z = zipfile.ZipFile(io.BytesIO(fetch(url,size-tail,tail)))
    for cell in CELLS:
        for key,member,dtype,n,side,trim in [("raw","RawSIMData_level_02","<u2",9,512,5),
                                             ("gt","SIM_gt","<f4",1,1024,10)]:
            item = z.getinfo(f"BioTISR_{kind}/Cell_{cell:03d}/{member}.mrc")
            path = ROOT/key/f"{kind}_Cell_{cell:03d}_level_02.tif"
            path.parent.mkdir(exist_ok=True,parents=True)
            if path.exists():
                continue
            length = 1024+n*side*side*np.dtype(dtype).itemsize
            buf = fetch(url,size-tail+item.header_offset,length+65536)
            assert buf[:4]==b'PK\x03\x04' and item.compress_type==8
            a,b = struct.unpack_from("<HH",buf,26)
            assert buf[30:30+a].decode()==item.filename
            data = zlib.decompressobj(-15).decompress(buf[30+a+b:],length)
            assert len(data)==length and struct.unpack_from("<4i",data)==(side,side,20*n,6 if n==9 else 2)
            assert struct.unpack_from("<i",data,92)[0]==0
            x = np.frombuffer(data,dtype,offset=1024).reshape(n,side,side)[:,trim:-trim,trim:-trim]
            if n==1:
                x=x[0]
            assert np.isfinite(x).all() and np.ptp(x)>0
            tmp=path.with_suffix(".partial")
            tifffile.imwrite(tmp,x,photometric="minisblack")
            assert np.array_equal(x,tifffile.imread(tmp))
            tmp.rename(path)
            print(key,path.name,hashlib.sha256(x.tobytes()).hexdigest(),flush=True)


if __name__=="__main__":
    for kind in SOURCES:
        acquire(kind)
