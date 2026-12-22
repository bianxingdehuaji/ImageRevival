"""Fetch only time point 1 from selected BioTISR 2D microtubule MRCs."""
from pathlib import Path
import numpy as np
import tifffile,time,hashlib
from concurrent.futures import ThreadPoolExecutor
PROJECT_ROOT=Path(__file__).resolve().parents[1]
ROOT=PROJECT_ROOT/'datasets/Task4/external_biotisr'
CELLS=tuple(range(1,56,6))
# Zenodo archive has the same raw and reference content under 049 and 054.
DUPLICATES={54:49}
HOLDOUT=tuple(i for i in range(1,56) if i not in CELLS and i not in DUPLICATES)
import urllib.request as http,io,zipfile,struct,zlib
URL='https://zenodo.org/records/13843670/files/BioTISR_Microtubules.zip'
SIZE=13870087146
def request(a,b):
    req=http.Request(URL,headers={'Range':f'bytes={a}-{b-1}'})
    with http.urlopen(req,timeout=50) as r:
        assert r.status==206 and r.headers['Content-Range']==f'bytes {a}-{b-1}/{SIZE}',r.headers
        data=r.read()
        assert len(data)==b-a
        return data
def members():
    start=SIZE-262144
    f=zipfile.ZipFile(io.BytesIO(fetch(start,SIZE)))
    for z in f.infolist():
        z.header_offset+=start
        yield z

def fetch(a,b):
    for i in range(4):
        try:return request(a,b)
        except Exception:
            if i==3:raise
            time.sleep(3*(i+1))
def get(z):
    cell=int(z.filename.split('/')[1][-3:])
    raw='RawSIMData' in z.filename
    dest=ROOT/('raw' if raw else 'gt')/f'Microtubules_Cell_{cell:03d}_level_02.tif'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        size=512 if raw else 1024
        dtype='<u2' if raw else '<f4'
        n=9 if raw else 1
        start=z.header_offset
        data=fetch(start,start+1024+size*size*n*np.dtype(dtype).itemsize+65536)
        assert data[:4]==b'PK\x03\x04' and z.compress_type==8
        a,b=struct.unpack_from('<HH',data,26)
        assert data[30:30+a].decode()==z.filename
        buf=zlib.decompressobj(-15).decompress(data[30+a+b:],1024+size*size*n*np.dtype(dtype).itemsize)
        assert struct.unpack_from('<4i',buf)==(size,size,20*n,6 if raw else 2)
        assert struct.unpack_from('<i',buf,92)[0]==0
        arr=np.frombuffer(buf,dtype,offset=1024,count=n*size*size).reshape(n,size,size)
        arr=arr[:,5:-5,5:-5] if raw else arr[0,10:-10,10:-10]
        assert np.isfinite(arr).all() and arr.max()>arr.min()
        tifffile.imwrite(dest,arr,photometric='minisblack')
    print(dest.name,dest.parent.name,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)

def audit_sources():
    import hashlib
    from scipy import ndimage as ndi
    def fingerprint(im):
        z=ndi.zoom(im.astype(float),64/im.shape[0],order=1)
        z-=ndi.gaussian_filter(z,3)
        return z/np.linalg.norm(z)
    ref=[]
    seen=set()
    for split in ['train','val']:
        for path in sorted((ROOT.parent/split/'gt').glob('Microtubules*.tif')):
            z=tifffile.imread(path)
            seen.add(hashlib.sha256(z.tobytes()).digest())
            ref.append(fingerprint(z))
    assert len(ref)==149
    spectra=np.fft.rfft2(np.array(ref))
    for f in sorted((ROOT/'gt').glob('*.tif')):
        cell=int(f.name.split('_')[2])
        if cell in DUPLICATES:
            for folder in ('gt','raw'):
                ref=f.name.replace(f'_{cell:03d}_',f'_{DUPLICATES[cell]:03d}_')
                assert (ROOT/folder/f.name).read_bytes()==(ROOT/folder/ref).read_bytes()
            print('EXCLUDED duplicate',cell,DUPLICATES[cell])
            continue
        gt=tifffile.imread(f)
        raw=tifffile.imread(ROOT/'raw'/f.name).astype(float)
        assert hashlib.sha256(gt.tobytes()).digest() not in seen
        seen.add(hashlib.sha256(gt.tobytes()).digest())
        z=fingerprint(gt)
        best=max(np.fft.irfft2(spectra*np.fft.rfft2(np.rot90(a,k)).conj(),s=(64,64),axes=(-2,-1)).max()
                 for a in (z,z.T) for k in range(4))
        wf=ndi.gaussian_filter(raw.mean(0),1)
        small=ndi.gaussian_filter(gt.reshape(502,2,502,2).mean((1,3)),1)
        print(f.name,round(best,3),round(np.corrcoef(wf.ravel(),small.ravel())[0,1],3),
              hashlib.sha256(f.read_bytes()).hexdigest()[:12],
              hashlib.sha256((ROOT/'raw'/f.name).read_bytes()).hexdigest()[:12])

if __name__=='__main__':
    import sys
    if '--audit' in sys.argv:
        audit_sources()
        raise SystemExit(0)
    files={z.filename:z for z in members()}
    cells=HOLDOUT if '--holdout' in sys.argv else CELLS
    todo=[files[f'BioTISR_Microtubules/Cell_{cell:03d}/{name}.mrc'] for cell in cells for name in ('RawSIMData_level_02','SIM_gt')]
    with ThreadPoolExecutor(3) as pool:
        tasks=[pool.submit(get,z) for z in todo]
        for task in tasks:task.result()

