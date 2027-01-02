"""v2.2 read-only sources, locked field-level output and no model updates."""
import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,time,hashlib,sqlite3,platform
from pathlib import Path
import numpy as np
import tifffile
from scipy.ndimage import rotate
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root),str(here)]
ar=root/'output/Task4/PI_sLSSIM/archive_records'
out=ar/'v2_2_master'
old=ar/'v2_1_phase2_builder_b'
data=root/'datasets/Task4'
load=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
cfg=load(out/'protocol.json')
p2=load(out/'p2_protocol.json')
db=root/'db/sim_experiments.db'
def save(p,rec):
    txt=json.dumps(rec,allow_nan=False,default=lambda v:v.tolist(),indent=1)
    if p.exists():
        assert load(p)==json.loads(txt),p
    else:
        with p.open('x',encoding='utf8') as stream:stream.write(txt)

def verify():
    assert sha(db)=='1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643'
    assert sha(root/'db/experiments.db')=='d0e7fec24ef81627486123cd343c7d21e65d31b6adc19ffd0c8db25f95b0764a'
    pr=load(old/'c38_dual/protocol.json')
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as con:
        for model,runs in cfg['runs'].items():
            for rid,seed in zip(runs,cfg['seeds']):
                ck=pr['models_and_runs'][str(rid)]
                path=con.execute('SELECT ckpt_path FROM sim_runs WHERE run_id=?',(rid,)).fetchone()[0]
                assert ck['seed']==seed and ck['model']==model and path==ck['ckpt_path']
                assert sha(root/path)==ck['ckpt_sha256']==load(old/'argosim_eval/protocol.json')['ckpt_sha256'][str(rid)]
    names=[f'Microtubules_Cell_{i:03d}_level_02.tif' for i in cfg['cells']]
    assert len(names)==44 and set(names)=={r['file'] for r in load(ar/'c34_review/external.json')['manifest'] if r['c20']}
    raw={}
    for f in names:
        ref=load(ar/'c44_oe_bridge/C20'/(f+'.json'))
        raw[f]={t:sha(data/'external_biotisr'/t/f) for t in ['raw','gt']}
        assert all(raw[f][t]==ref[t] for t in raw[f])
        assert sha(ar/'c36/hifi_transfer'/(f+'.json'))==ref['source']
    for t in load(old/'argosim/source_manifest.json')['members']:
        assert sha(data/'external_v21b/argosim'/t['member'])==t['sha256']
    files=[here/n for n in ['v22a_hifi.m','v22a_run.py','audit_c36_hifi.py','audit_c36_carrier.py','v21b_argosim_fetch_check.py','run_c32_suite.py','run_c31_broadnet.py','c25_demod_stem.py','eval_c34_biotisr.py','review_c34_frozen.py','c38_gpu.py','eval_c33_optics.py','review_c34_widths.py','v21b_argosim_eval.py']]
    files+=[out/'protocol.json',out/'p2_protocol.json',old/'argosim_eval/protocol.json',old/'argosim/source_manifest.json',root/'Task5/external/HIFI-SIM/HIFI_from_image_stack.m']
    save(out/'seal.json',dict(raw=raw,weights=pr['models_and_runs'],sha={p.relative_to(root).as_posix():sha(p) for p in files},python=platform.python_version(),numpy=np.__version__))
    return names

def geometry(names):
    from audit_c36_hifi import disambiguate
    res={}
    for f in names:
        raw=tifffile.imread(data/'external_biotisr/raw'/f)
        rec=load(out/'est'/(f+'.json'))
        assert rec['field']==f
        item={}
        for i,h in enumerate(['H0','H1']):
            assert abs(rec[h]['nm']-cfg['nm'][i])<1e-10
            k,p=disambiguate(raw,rec[h]['params'])
            ratio=np.max(p,1)/np.min(p,1)
            t=np.sort(np.degrees(np.arctan2(k[:,0],k[:,1]))%180)
            gap=np.diff(np.r_[t,t[0]+180])
            item[h]=dict(k=k,sign_ratio=ratio,gaps=gap,gap_error=max(abs(gap-60)),fallback=rec[h]['fallback'])
        item['replay']=np.max(abs(item['H0']['k']-np.array(load(ar/'c36/hifi_transfer'/(f+'.json'))['k'])))*1004
        item['shift']=abs(item['H1']['k']-item['H0']['k']).max(1)*1004
        res[f]=item
    save(out/'geometry.json',res)
    worst=max(r['replay'] for r in res.values())
    print('H0 max bin error',worst,flush=True)
    assert worst<=1e-6
    return res

def profiles(y):
    res={}
    for name,order,delta,half in [('primary',3,0,120),('linear',1,0,120),('plus',3,.15,120),('minus',3,-.15,120),('short',3,0,60)]:
        # Identical transform on the full grid; save only the 1-D means.
        rot=rotate(y,p2['angle']+delta,reshape=False,order=order)
        res[name]=rot[502-half:502+half].mean(0)
    return res

def target():
    from v21b_argosim_fetch_check import decode_zarr_array
    import cv2
    folder=data/'external_v21b/argosim'/load(old/'argosim/metadata.json')['first_group_root']
    im,gain,offset=[decode_zarr_array(folder/t) for t in ('imgs_raw','gain','offset')]
    crop=np.maximum((im.reshape(9,950,950)-offset)/gain,0).astype('f')[:,224:726,224:726]
    wf=cv2.resize(crop.mean(0),(1004,1004),interpolation=cv2.INTER_CUBIC)
    save(out/'wf.json',profiles(wf))
    return (crop/crop.max()*65535.).astype('f')

def feature(model,raw,k):
    from audit_c36_carrier import transferred
    import run_c32_suite as c
    calls=[]
    def observe(frame,event,result):
        if event=='return' and frame.f_code.co_name=='_blind_estimate_direction' and result is not None:
            calls.append([np.asarray(result[0]).tolist(),float(result[1]),float(result[2])])
    sys.setprofile(observe)
    try:
        ft=transferred(raw,k) if model=='Two' else c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=k)
    finally:sys.setprofile(None)
    assert len(calls)==3 and np.max(abs(np.array([v[0] for v in calls])-k))<1e-10,calls
    return ft,calls

def run(stage):
    names=verify()
    if stage=='seal':return
    if stage=='p1':
        geo=geometry(names)
    elif stage=='p2':
        names=['argo']
        argo=target()
    else:raise ValueError(stage)
    import torch
    from review_c34_widths import get_model,c
    from eval_c34_biotisr import predict,cosine
    from review_c34_frozen import spectrum
    from eval_c33_optics import w
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=True
    save(out/'environment.json',dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version()))
    dest=out/stage
    dest.mkdir(exist_ok=True)
    models={i:get_model(i)[1] for ids in cfg['runs'].values() for i in ids}
    with torch.inference_mode():
        for f in names:
            if stage=='p1':
                raw=tifffile.imread(data/'external_biotisr/raw'/f)
                gt=tifffile.imread(data/'external_biotisr/gt'/f).astype(float)
                refs={t:spectrum(arr) for t,arr in [('clipped',c.norm_gt_01(gt)),('signed',gt)]}
                ks={h:geo[f][h]['k'] for h in ['H0','H1']}
            else:
                raw=argo
                ks=load(old/'argosim_eval/protocol.json')['carriers_cyc_per_hr_px']
                wf=c.align_raw_stack_to_size(c.norm_raw_01(raw),1004,1004).mean(0)
            for tag,k in ks.items():
                for model,ids in cfg['runs'].items():
                    paths=[dest/f'{f}_{tag}_{rid}.json' for rid in ids]
                    if all(p.exists() for p in paths):continue
                    ft,calls=feature(model,raw,np.array(k))
                    for seed,rid,p in zip(cfg['seeds'],ids,paths):
                        if p.exists():continue
                        start=time.time()
                        y=predict(models[rid],ft)
                        assert y.shape==(1004,1004) and np.isfinite(y).all()
                        rec=dict(field=f,source=tag,model=model,seed=seed,run=rid,k_phase_coh=calls)
                        if stage=='p1':
                            spec=spectrum(y)
                            rec['scores']={t:[cosine(a,b) for a,b in zip(spec,q)] for t,q in refs.items()}
                            rec['norms']={t:[float(np.linalg.norm(a)) for a in q] for t,q in dict(refs,pred=spec).items()}
                        else:
                            rec['wf_rse']=float(w.compute_squirrel_rse_and_r2(y,wf,psf_sigma_px=2.)[0])
                            rec['profiles']=profiles(y)
                        rec['seconds']=time.time()-start
                        save(p,rec)
                    print(f,tag,model,flush=True)
    assert len(list(dest.glob('*.json')))==(528 if stage=='p1' else 18)
if __name__=='__main__':run(sys.argv[1])
