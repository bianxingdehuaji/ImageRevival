"""Frozen DART-SIM PR-PPF adapter in dimensionless LR pixels. No native SIR binaries."""
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SRC = HERE/"external/DART-SIM"
sys.path[:0] = [str(SRC),str(HERE/"external/einops")]
from DART_SIM_model.network_phct import DARTSIM_PRPPF


def load_dart(name):
    path = SRC/"modles"/(name+"-hsnr.pth")
    m = DARTSIM_PRPPF(9,1,"RLFB+ET+Conv3","RLFB+DPMB+Conv3",True,48,
                      sym_k0_scale=.0025,sym_k0_angle_deg=.125,sym_phase=.025)
    m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return m.cuda().eval(),path


@torch.inference_mode()
def infer(m,x,triad):
    n = x.shape[1]
    assert x.shape==(9,502,502)
    out = np.zeros((2*n,2*n),np.float32)
    w = np.zeros_like(out)
    k = np.array([v[0] for v in triad])*2
    phase = np.array([v[1] for v in triad])
    for y in [0,123,246]:
        for z in [0,123,246]:
            # The reference renderer subtracts phase at the tile centre.
            ph = -(phase + 2*np.pi*(k @ np.array([y+128,z+128])))
            par = np.r_[k[:,::-1].ravel(),np.ones(3),np.angle(np.exp(1j*ph)),0.]
            t = torch.tensor(x[None,:,y:y+256,z:z+256],device="cuda",dtype=torch.float32)
            p = torch.tensor(par[None],device="cuda",dtype=torch.float32)
            v = m(t,p,[str(HERE/"dart_geometry.json")])[0,0].cpu().numpy()
            assert v.shape==(512,512) and np.isfinite(v).all()
            out[2*y:2*y+512,2*z:2*z+512] += v
            w[2*y:2*y+512,2*z:2*z+512] += 1
    assert w.min()>0
    return out/w
