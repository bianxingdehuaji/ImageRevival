"""C23 frozen BioSR controls. stdout JSON per field, no model updates."""
from pathlib import Path
import argparse,sys,sqlite3,json
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
import numpy as np
import torch,tifffile
from skimage.metrics import structural_similarity
from Task4.PI_sLSSIM.audit_external import ev,sites,profiles,detect,splits

def controls(x,seed):
    rng=np.random.default_rng(seed)
    dc=x.mean(1,keepdims=True)
    ac=x-dc
    yield 'full',x
    yield 'dc',np.broadcast_to(dc,x.shape)
    yield 'avg',np.broadcast_to(x.mean((0,1)),x.shape)
    yield 'cross',np.broadcast_to(x.mean(0,keepdims=True),x.shape)
    yield 'shuffle',np.take_along_axis(x,rng.random(x.shape).argsort(1),axis=1)
    # Randomize Fourier phase of AC with a common real all-pass filter per direction.
    u=np.fft.rfft2(rng.standard_normal(dc.shape))
    y=np.fft.irfft2(np.fft.rfft2(ac)*u/np.maximum(abs(u),1e-15),s=x.shape[-2:],axes=(-2,-1))
    yield 'spectrum',dc+y
    yield 'reverse',x[:,::-1]

def run(args):
    db=sqlite3.connect((PROJECT_ROOT/'db/sim_experiments.db').as_uri()+'?mode=ro',uri=True)
    device=torch.device('cuda')
    torch.backends.cudnn.benchmark=True
    root=PROJECT_ROOT/'datasets/Task4/val'
    for run in args.runs:
        path=PROJECT_ROOT/db.execute('select ckpt_path from sim_runs where run_id=?',(run,)).fetchone()[0]
        m,cfg=ev.load_entry_model(args.ckpt or path,device)
        assert cfg['input_mode']=='full9' and not cfg['frame_equalize']
        if args.trained_run:
            path=PROJECT_ROOT/db.execute('select ckpt_path from sim_runs where run_id=?',(args.trained_run,)).fetchone()[0]
            trained,other=ev.load_entry_model(path,device)
            assert other['input_mode']=='dc3' and not other['frame_equalize']
        for i,f in enumerate(sorted((root/'raw').glob('*.tif'))):
            x=tifffile.imread(f).astype(float).reshape(3,3,502,502)
            x=(x-x.min())/(x.max()-x.min())
            gt=ev.load_grayscale_2d(root/'gt'/f.name)
            micro='Microtubules' in f.name
            if micro:a,b,_=sites(gt)
            win=np.outer(np.hanning(len(gt)),np.hanning(len(gt)))
            freq=np.fft.fftfreq(len(gt))
            r=np.hypot(freq[:,None],freq)
            band=(r>=.15)&(r<.25)
            def spec(z):return np.fft.fft2((z-z.mean())*win)[band]
            target=spec(gt)
            res={}
            variants=[('full',x),('trained',x)] if args.trained_run else controls(x,2300+i)
            for key,v in variants:
                model,config=(trained,other) if key=='trained' else (m,cfg)
                raw=ev.align_raw_stack_to_size(v.reshape(9,502,502).astype(np.float32),1004,1004)
                z=ev.infer_tiled_raised_cosine(model,raw,device=device,psf_sigma_px=config['psf_sigma'],
                       input_mode=config['input_mode'],frame_equalize=False)
                if key=='full':base=z
                h=spec(z)
                row=[-10*np.log10(np.mean((z-gt)**2)),structural_similarity(gt,z,data_range=1.),
                     np.linalg.norm(h-target)/np.linalg.norm(target),
                     np.vdot(h,target).real/(np.linalg.norm(h)*np.linalg.norm(target)),
                     np.mean(abs(z-base)),np.mean((v<0)|(v>1))]
                if micro:
                    hit=detect(profiles(z,a),a[3]-a[2])['hit']
                    fp=splits(profiles(z,b)[:,:17])
                    if key=='full':ref=hit;neg=fp
                    row.extend([hit.sum(),(hit&~ref).sum(),(ref&~hit).sum(),fp.sum(),len(hit),len(fp),(fp&~neg).sum()])
                res[key]=row
            print('FIELD',json.dumps([run,f.stem,res],default=lambda x:x.item()),flush=True)
            if args.one:break
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--runs',nargs='+',type=int,default=[13,17,94,100])
    p.add_argument('--one',action='store_true')
    p.add_argument('--ckpt',type=Path)
    p.add_argument('--trained-run',type=int)
    args=p.parse_args()
    if (args.ckpt or args.trained_run) and len(args.runs)!=1:p.error('specify one run')
    run(args)
