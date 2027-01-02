"""One locked test stream, local eval-only DB, no saved images."""
from r2_pilot import *
import torch,time
from concurrent.futures import ThreadPoolExecutor
from skimage.metrics import structural_similarity
from Task4.optical_metrics import compute_squirrel_rse_and_r2
from db import sim_experiment_db as db
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def make(args):
    f,i=args
    return block(False,f,i)
def getft(args):
    raw,k=args
    ft,aux=feature(raw,k)
    assert np.isfinite(ft).all()
    return np.concatenate((ft,psf)).astype('f'),aux
freq=np.fft.fftfreq(256)
rad=np.hypot(freq[:,None],freq)
masks=[(rad>=lo)&(rad<hi) for lo,hi in [(.15,.30),(.22,.34)]]
win=np.outer(np.hanning(256),np.hanning(256))
def spec(z):return np.fft.fft2((z-z.mean())*win)
def score(args):
    z,g,w=args
    z=z.astype(float)
    mse=np.mean((z-g)**2)
    a,t=spec(z),spec(g)
    hf=[np.vdot(a[m],t[m]).real/(np.linalg.norm(a[m])*np.linalg.norm(t[m])) for m in masks]
    v=[-10*np.log10(mse),structural_similarity(z,g,data_range=1.),*hf,np.sqrt(mse/np.mean(g*g)),compute_squirrel_rse_and_r2(z,w,psf_sigma_px=2.)[0]]
    assert np.isfinite(v).all()
    return list(map(float,v))
psf=b.make_psf_channel(256,256)
@torch.inference_mode()
def main():
    start=time.time()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=True
    dev=read(P/'dev.json')
    assert gate(dev['blocks'])==dev['gate'] and dev['gate']['passed']
    assert hashes()==read(P/'protocol.json')['hashes']
    meta=read(P.parent/'c50_classic_aniso/three_seed_summary.json')['pairs']
    order=[173,195,197,219,221,220]
    weights=[a['weights'][i] for i in range(2) for a in meta]
    assert [w['run'] for w in weights]==order and all(sha(ROOT/w['path'])==w['sha256'] for w in weights)
    save(P/'lock.json',dict(code=sha(Path(__file__)),dev=sha(P/'dev.json'),order=order,weights=weights,arms='ABCT',metrics=['psnr','ssim','hf15','hf22','nrmse','wf_rse'],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))
    with ThreadPoolExecutor(5) as pool:
        data=list(pool.map(make,itertools.product(range(3),range(16))))
        rows=[z[3] for z in data]
        assert len(set(k for v in rows+dev['blocks'] for k in v['raw']))==216
        g=gate(rows)
        save(P/'test_gate.json',dict(gate=g,blocks=rows))
        print(g,flush=True)
        if not g['passed']:return
        nets=[]
        for l,w in enumerate(weights):
            ck=torch.load(ROOT/w['path'],map_location='cpu',weights_only=True)
            assert ck['seed']==[42,123,2026][l%3] and ck['arm']=='aniso_diff_wiener'
            net=c.build_model(ck['arm'])
            net.load_state_dict(ck['model_state_dict'])
            nets.append(net.eval().to('cuda',memory_format=torch.channels_last))
        for h,(raw,gt,k,r) in enumerate(data):
            wf=[b.compute_arm_hr_feature('full9',x).mean(0) for x in raw]
            inputs,aux=zip(*pool.map(getft,[(raw[j],k[j,a]) for j in range(4) for a in range(4)]))
            x=torch.as_tensor(np.stack(inputs),device='cuda').contiguous(memory_format=torch.channels_last)
            jobs=[]
            for net in nets:
                pred=torch.cat([net(v)[:,0] for v in x.split(8)]).clip(0,1).cpu().numpy()
                jobs.extend(pool.submit(score,(z,gt[j//8],wf[j//4])) for j,z in enumerate(pred))
            sc=np.asarray([j.result() for j in jobs]).reshape(6,4,4,6)
            save(P/f'block{h:02}.json',dict(block=h,raw=r['raw'],injected=k.tolist(),phase_coh=aux,features=list(map(fingerprint,inputs)),scores=sc.tolist()))
            if h%4==0: print(h,round(time.time()-start),flush=True)
    dest=P/'eval.db'
    db.init_sim_db(db_path=dest)
    ids=[db.log_sim_run(f'r2_pilot01_{w["run"]}',task_tag='Task4',loss_config=f'run_type=eval_only;R221={w["run"]};R2=pilot01',ckpt_path=w['path'],db_path=dest) for w in weights]
    for h in range(48):
        mat=read(P/f'block{h:02}.json')['scores']
        for l,j,a in itertools.product(range(6),range(4),range(4)):
            ps,ss,_,_,nr,rs=mat[l][j][a]
            db.log_sim_metric(ids[l],f'{h:02}_{j}_{chr(65+a) if a<3 else "T"}',ps,ss,model_nrmse=nr,squirrel_rse=rs,eval_split='r2_pilot01',db_path=dest)
    save(P/'complete.json',dict(ids=ids,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':main()
