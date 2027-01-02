"""Isolated fresh C23 replay, with executable source snapshot and no resume branch."""
import sys
from pathlib import Path
import json, hashlib, torch
from r221_close_optics import P, D, R, sha, read, store
import r221_lb2_lb05_core as core

def main():
    out=D/'c23'
    dest=out/'fresh.json'
    assert not dest.exists(), 'Frozen result already present'
    corepath=Path(core.__file__).resolve()
    assert sha(corepath)=='092dbe6a8ea7ba15e78dba98649c92b6a5620e7ac1f0e5852e3515fd38e9b575'
    old=R/'v1/lb05_c23_val16.json'
    rows=read(old)['rows']
    lock={r['run_id']:r['ckpt_sha256'] for r in rows}
    assert len(rows)==96 and sorted(lock)==[17,94,100,122,123,124]
    for rid,h in lock.items():
        assert core.get_run_weight(rid)['sha256']==h
    files=[Path(__file__).resolve(),corepath,Path(__file__).with_name('pi_slssim_model.py'),
           Path(__file__).with_name('run_c32_suite.py'),Path(__file__).with_name('r221_close_optics.py')]
    source={p.relative_to(P).as_posix():dict(sha=sha(p),utf8=p.read_bytes().decode('utf8')) for p in files}
    store(out/'source.json',source)
    store(out/'protocol.json',dict(prev=sha(old),source=sha(out/'source.json'),weights=lock,
        psnr_tolerance=.001,ssim_tolerance=.0001,torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),entry='run_c23 only, no main() or resume'))
    def capture(path,data):
        assert path.name=='lb05_c23_val16.json'
        store(dest,data)
        return sha(dest)
    core.OUT=out
    core.save_json=capture
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=True
    with torch.inference_mode():
        core.run_c23(torch.device('cuda'),sha(corepath))
    print('Fresh C23:',sha(dest))

if __name__=='__main__':
    main()

