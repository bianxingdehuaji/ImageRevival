"""C5/C6: fit shared Zernike pupil on BioSR 08, score held-out modulation."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from functools import lru_cache

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
from Task4.calibrate_biosr import DATA, read, shift, PHI, REF, carrier
from Task4.phase_audit import XY, FOLDS
from Task4.physics_priors import _eval_noll_zernike_mode
from db.sim_experiment_db import get_sim_connection, init_sim_db, log_sim_run

MODES = (4,5,6,7,8,11)
CUT = {"CCPs":.15,"Microtubules":.17}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEPTH = .25  # additional defocus, waves RMS
N = 256


@lru_cache(maxsize=8)
def aperture(kind,device):
    f = np.fft.fftfreq(N)
    rho = np.hypot(f[:,None],f)/(CUT[kind]/2)
    theta = np.arctan2(f[:,None],f)
    basis = np.stack([_eval_noll_zernike_mode(i,np.minimum(rho,1),theta) for i in MODES])
    return torch.tensor(rho<=1,device=device),torch.tensor(basis,dtype=torch.float32,device=device)


def kernel(kind,z):
    pupil,basis = aperture(kind,z.device)
    wave = (z[:,None,None]*basis).sum(0)
    image = torch.fft.fftshift(torch.fft.ifft2(pupil*torch.exp(2j*torch.pi*wave))).abs().square()
    image = image[N//2-20:N//2+21,N//2-20:N//2+21]
    return image/image.sum()


def transfer(psf,n):
    return torch.fft.fft2(torch.roll(F.pad(psf,(0,n-41,0,n-41)),(-20,-20),(-2,-1)))


def demod(raw):
    return ((2*raw[:,0]-raw[:,1]-raw[:,2])/3 + 1j*(raw[:,2]-raw[:,1])/np.sqrt(3)).astype("complex64")


def illum(g,k):
    t = np.arange(g.shape[0],dtype="f")*(2*np.pi/1004)
    return g*np.exp(1j*(k[:,0,None,None]*t+k[:,1,None,None]*t[:,None]))


def load_audit(kind,level):
    with get_sim_connection() as conn:
        row = conn.execute("SELECT loss_config FROM sim_runs WHERE model_name=? ORDER BY run_id DESC LIMIT 1",
                           (f"C1-C4 {kind} {level} gaussian120",)).fetchone()
    if not row:
        raise RuntimeError("Run Task4/phase_audit.py first")
    return json.loads(row[0])


def fit_pupil(kind,paths,records):
    # Keep one central crop per calibration cell. Discard convolution wrap-around.
    x,y = [],[]
    for path in paths:
        g,a = read(path)
        k = np.mean([fold["carriers"] for fold in records[path.name]["folds"]],0).astype("f")
        x.append(illum(shift(g,XY[kind]),k)[:,374:630,374:630])
        y.append(demod(a)[:,199:303,199:303])
    spectrum = torch.fft.fft2(torch.tensor(np.stack(x),device=DEVICE))
    truth = torch.tensor(np.stack(y),device=DEVICE).flatten(2)
    truth = truth/torch.linalg.vector_norm(truth,dim=-1,keepdim=True).clamp_min(1e-8)
    best,zbest = -1,None
    for sign in [1,-1]:
        z = torch.tensor([.03,.01*sign,-.01,0.,0.,.01],device=DEVICE,requires_grad=True)
        opt = torch.optim.Adam([z],lr=.006)
        for step in range(100):
            pred = torch.fft.ifft2(spectrum*transfer(kernel(kind,z),N))
            pred = pred.reshape(len(x),3,128,2,128,2).mean((3,5))[:,:,12:-12,12:-12].flatten(2)
            num = (pred.conj()*truth).sum(2).abs().square()
            score = (num/pred.abs().square().sum(2).clamp_min(1e-10)).mean() - .02*z.square().sum()
            if score.item()>best:
                best,zbest = score.item(),z.detach().clone()
            opt.zero_grad()
            (-score).backward()
            opt.step()
            with torch.no_grad():
                z.mul_(min(1.,.15/max(z.norm().item(),1e-8)))
    return zbest


def optics(kind,z):
    dz = torch.zeros_like(z)
    dz[0] = DEPTH
    return torch.stack([kernel(kind,v) for v in (z*0,z,z+dz)])


def propagate(g,k,otf):
    signal = torch.as_tensor(illum(g,np.asarray(k,dtype="f")),device=otf.device)
    spectrum = torch.fft.fft2(signal,s=(1050,1050))
    blurred = torch.fft.ifft2(spectrum[None]*otf[:,None])[...,:1004,:1004]
    return blurred.reshape(len(otf),3,502,2,502,2).mean((3,5)).cpu().numpy()


def regress(features,truth,mask):
    x = features[:,mask].T.astype(complex)
    gram = x.conj().T@x
    ridge = np.diag([1e-6,.01][:len(features)])*gram[0,0].real
    return np.linalg.solve(gram+ridge+np.eye(len(features))*1e-12,x.conj().T@truth[mask])


def evaluate(kind,paths,records,z,training):
    otf = transfer(optics(kind,z),1050)
    rows,cal = {},{}
    for path in paths:
        gt,raw = read(path)
        g = shift(gt,XY[kind])
        target = demod(raw)
        pred = np.zeros((3,*target.shape),dtype="complex64")
        for (train,test),fold in zip(FOLDS,records[path.name]["folds"]):
            features = propagate(g,fold["carriers"],otf)
            for j,idx in enumerate(([0],[1],[1,2])):
                for i in range(3):
                    xx = features[idx,i]
                    coeff = regress(xx,target[i],train)
                    pred[j,i,test] = (coeff[:,None]*xx[:,test]).sum(0)
        energy = np.mean(abs(target)**2)
        rows[path.name] = [float(1-np.mean(abs(p-target)**2)/energy) for p in pred]
        if training:
            mask = np.zeros((502,502),bool)
            mask[12:-12,12:-12] = True
            k = np.stack([carrier(g,raw[i],mask,REF[i]) for i in range(3)])
            features = propagate(g,k,otf)[1:]
            coeff = np.array([regress(features[:,i],target[i],mask) for i in range(3)])
            cal[path.name] = dict(k=k.tolist(),real=coeff.real.tolist(),imag=coeff.imag.tolist())
    return rows,cal


def main():
    init_sim_db()
    for kind in XY:
        paths = sorted((DATA/"train/raw").glob(kind+"*08.tif"))
        # Every third cell stays out of the shared pupil fit at every dose.
        used = [p for i,p in enumerate(paths) if i%3!=0]
        z = fit_pupil(kind,used,load_audit(kind,"08"))
        print(kind,"waves",z.tolist(),flush=True)
        for level in ["08","05","02","04"]:
            is_train = level!="04"
            samples = sorted((DATA/("train" if is_train else "val")/"raw").glob(kind+"*_"+level+".tif"))
            rows,cal = evaluate(kind,samples,load_audit(kind,level),z,is_train)
            hold = list(rows.values())[::3] if is_train else list(rows.values())
            config = dict(z=z.tolist(),cutoff=CUT[kind],depth=DEPTH,cal=cal,phase_r2=rows,
                          pupil_fit=[p.name for p in used],methods=["Airy","Zernike","Zernike+defocus"])
            run = log_sim_run(model_name=f"C56 {kind} {level}",task_tag="Task4",
                              loss_config=json.dumps(config,allow_nan=False))
            print(run,kind,level,len(hold),np.mean(hold,0),flush=True)


def training_calibration():
    """Read training-only per-stack nuisance fits. No validation metadata."""
    config = {}
    ids = []
    with get_sim_connection() as conn:
        for kind in XY:
            for level in ("02","05","08"):
                row = conn.execute("SELECT run_id,loss_config FROM sim_runs WHERE model_name=? ORDER BY run_id DESC LIMIT 1",
                                   (f"C56 {kind} {level}",)).fetchone()
                if row is None:
                    raise ValueError("Run Task4/pupil_fit.py first")
                ids.append(row[0])
                data = json.loads(row[1])
                for name,info in data["cal"].items():
                    config[name] = (list(XY).index(kind),data["z"],info)
    return ids,config


@lru_cache(maxsize=12)
def detector(path):
    import tifffile
    return tifffile.imread(path)


def measurement(path,config,top,left,size,fx,fy):
    idx,_,info = config[path.name]
    y,x,h = top//2,left//2,size//2
    raw = detector(path)[:,y:y+h,x:x+h].astype("f")
    coord = np.array([top,left,fx,fy,idx],dtype="f")
    return tuple(torch.as_tensor(t,dtype=torch.float32) for t in
                 (raw,coord,info["k"],info["real"],info["imag"]))


class RawPhaseLoss(torch.nn.Module):
    """Compare the AC components of all 9 native frames in camera units."""
    def __init__(self,config,hetero,size):
        super().__init__()
        if size<64 or size%2:
            raise ValueError("Use even crops >=64")
        self.hetero = hetero
        self.size = size
        self.n = size+40
        filters = []
        for i,kind in enumerate(XY):
            z = next(t[1] for t in config.values() if t[0]==i)
            filters.append(transfer(optics(kind,torch.tensor(z))[1:],self.n))
        self.register_buffer("filters",torch.stack(filters))
        self.register_buffer("shifts",torch.tensor(list(XY.values())))
        self.register_buffer("axis",torch.arange(size,dtype=torch.float32))
        self.register_buffer("phase",torch.exp(1j*torch.tensor(PHI,dtype=torch.float32)))

    def forward(self,pred,raw,coord,k,re,im,*,components=False):
        with torch.autocast(device_type=pred.device.type,enabled=False):
            b = pred.shape[0]
            h = self.size
            idx = coord[:,4].long()
            # Undo patch flips. Measured frames here retain their original phase order.
            g = pred.float()
            for axis,col in [(-1,2),(-2,3)]:
                g = torch.where(coord[:,col,None,None,None].bool(),g.flip(axis),g)
            x = self.axis[None,None,:].expand(b,h,h)
            y = x.transpose(1,2)
            grid = torch.stack([x,y],-1)-self.shifts[idx,None,None,:]
            g = F.grid_sample(g,grid*(2/(h-1))-1,align_corners=True,padding_mode="border")
            xx = x+coord[:,1,None,None]
            yy = y+coord[:,0,None,None]
            angles = (2*torch.pi/1004)*(xx[:,None]*k[:,:,0,None,None]+yy[:,None]*k[:,:,1,None,None])
            spectrum = torch.fft.fft2(g*torch.exp(1j*angles),s=(self.n,self.n))
            weight = torch.complex(re,im).transpose(1,2)
            filt = (self.filters[idx,:,None]*weight[:,:,:,None,None]).sum(1)
            projected = torch.fft.ifft2(spectrum*filt)[...,:h,:h]
            projected = projected.reshape(b,3,h//2,2,h//2,2).mean((3,5))
            sim = (projected[:,:,None]*self.phase[:,None,None]).real
            frames = raw.reshape_as(sim)
            dc = frames.mean(2,keepdim=True)
            residual = (sim-(frames-dc))[...,11:-11,11:-11]
            mean = dc if self.hetero else dc.mean((1,3,4),keepdim=True)
            variance = (2.11*(mean-100)+8).clamp_min(8)
            if self.hetero:
                variance = variance[...,11:-11,11:-11]
            if components:
                return residual, variance
            return (residual.square()/variance).mean()


if __name__=="__main__":
    main()
