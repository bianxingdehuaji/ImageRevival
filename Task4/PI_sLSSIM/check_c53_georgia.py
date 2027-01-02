"""Georgia TIRF-SIM precheck. No reference image or model-based frame selection."""
from bsim_c53_data import DATA,D,np,tifffile,json,hashlib
from urllib.request import urlopen

URL="https://github.com/fairSIM/test-datasets/releases/download/TIRF-SIM-Georgia/TIRF_Tubulin_525nm.tif"


def main():
    path=DATA/"TIRF_Tubulin_525nm.tif"
    if not path.exists():
        with urlopen(URL,timeout=45) as f:
            payload=f.read()
        assert len(payload)==1379685 and payload[:2] in (b'II',b'MM')
        with path.open("xb") as f:
            f.write(payload)
    with tifffile.TiffFile(path) as f:
        assert len(f.pages)==9
        x=np.stack([pg.asarray() for pg in f.pages])
    assert x.shape==(9,256,256)
    q=[]
    for g in x.reshape(3,3,256,256):
        ac=(g*np.exp(-2j*np.pi*np.arange(3)/3)[:,None,None]).mean(0)
        z=abs(np.fft.fft2((ac-ac.mean())*np.outer(np.hanning(256),np.hanning(256))))
        iy,ix=np.unravel_index(z.argmax(),z.shape)
        q.append(np.fft.fftfreq(256)[[iy,ix]]/2)
    q=np.array(q)
    r=np.linalg.norm(q,axis=1)
    ang=np.sort(np.degrees(np.arctan2(q[:,0],q[:,1]))%180)
    gaps=np.diff(np.r_[ang,ang[0]+180])
    ok=bool(np.ptp(r)<.10*r.mean() and np.all((gaps>=45)&(gaps<=75)))
    result=dict(source=URL,sha=hashlib.sha256(path.read_bytes()).hexdigest(),peaks=q.tolist(),
                radii=r.tolist(),gaps_deg=gaps.tolist(),accepted=ok)
    print(result)
    p=D/"georgia_check.json"
    if p.exists():
        assert json.loads(p.read_text())==result
    else:
        p.write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
