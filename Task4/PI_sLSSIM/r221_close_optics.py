"""R221: replay only missing optical side-table keys. No training or SQL writes."""
from pathlib import Path
import sys, json, hashlib, sqlite3, time, math
import torch, tifffile, numpy as np
from concurrent.futures import ThreadPoolExecutor

P = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(P))
from Task4.PI_sLSSIM import run_c27_biosr4 as b, run_c31_broadnet as u, run_c32_suite as c
from Task4.PI_sLSSIM.eval_c33_optics import optical

A = P/'output/Task4/PI_sLSSIM/archive_records'
R = A/'r221_look_back_II'
D = R/'closure_02'
T = P/'datasets/Task4/biosr4/val'
DB = P/'db/sim_experiments.db'
arms = {158:'adapt_stem',159:'heterodyne_dft',160:'triad_blind',161:'learn_adapter_aug',
        165:'multi_wiener_dc_anchor',169:'explicit_phys_router',193:'pedestal_decoupled_mw'}

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def store(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    z = json.dumps(x,indent=1,allow_nan=False)
    if p.exists():
        assert read(p)==json.loads(z),p
    else:
        with p.open('x',encoding='utf8') as f:
            f.write(z)

def prepare(rid,ck,n):
    raw=tifffile.imread(T/'raw'/n)
    gt=c.norm_gt_01(tifffile.imread(T/'gt'/n))
    arm=arms[rid]
    if rid==158:
        params={k:ck['training_args'][k] for k in ('cutoff_hr','wiener_w','z_mod')}
        feat=b.compute_arm_hr_feature(arm,raw,**params)
    elif rid<166:
        feat=u.compute_arm_feature(arm,raw)
    else:
        feat=c.adapt_feature_for_arm(arm,c.compute_arm_raw_feature(c.get_cache_key(arm),raw))
    assert feat.shape==(9,*gt.shape) and np.isfinite(feat).all()
    return raw,gt,feat

@torch.inference_mode()
def run(ids):
    assert torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=True
    assert sha(DB)=='1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643'
    db=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
    src=R/'review_01/optics.json'
    rows=[x for x in read(src)['rows'] if x['wf_rse_sigma2'] is None]
    assert len(rows)==238 and {x['run'] for x in rows}==set(arms)
    hist={x['run_id']:x for x in read(A/'plan_c_R221/runs.json')['SIM']['runs']}
    refs={p.name:read(p) for p in (A/'c52_cross/fields').glob('*.json')}
    for rid in ids:
        start=time.time()
        arm=arms[rid]
        path=P/db.execute('select ckpt_path from sim_runs where run_id=?',(rid,)).fetchone()[0]
        assert sha(path)==hist[rid]['sha256']
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert (ck['arm'],ck['seed'])==(arm,42)
        mod=b if rid==158 else u if rid<166 else c
        model=mod.build_model(arm)
        model.load_state_dict(ck['model_state_dict'],strict=True)
        model.eval().cuda()
        truth={r[0]:r[1:] for r in db.execute("select sample_name,model_psnr,model_ssim,metric_id from sim_metrics where run_id=? and eval_split='biosr4_val'",(rid,))}
        names=sorted(x['field'] for x in rows if x['run']==rid)
        assert len(names)==34 and names==sorted(truth)
        for n in names:
            for typ in ['raw','gt']:
                assert sha(T/typ/n)==refs[n+'.json'][typ],n
        dest=D/str(rid)
        lock=dict(run=rid,arm=arm,seed=42,checkpoint=sha(path),ckpt_path=path.relative_to(P).as_posix(),
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),precision='BF16 AMP',
                  input_hashes={n:[refs[n+'.json'][k] for k in ['raw','gt']] for n in names},
                  source={p.name:sha(p) for p in [Path(__file__),Path(mod.__file__),Path(__file__).with_name('eval_c33_optics.py'),Path(__file__).with_name('audit_weekly_report_suppl.py'),src]},
                  thresholds=dict(psnr=.001,ssim=.0001),training_args=ck['training_args'])
        store(dest/'protocol.json',lock)
        pending=[n for n in names if not (dest/'fields'/(n+'.json')).exists()]
        if not pending:continue
        print('start',rid,arm,len(pending))
        with ThreadPoolExecutor(max_workers=1) as pool:
            task=pool.submit(prepare,rid,ck,pending[0])
            for idx,n in enumerate(pending):
                raw,gt,feat=task.result()
                if idx+1<len(pending):
                    task=pool.submit(prepare,rid,ck,pending[idx+1])
                pred=mod.tiled_infer(model,feat,torch.device('cuda'))
                ps,ss=map(float,mod.compute_psnr_ssim(pred,gt))
                op=optical(pred,gt,raw)
                refp,refs0,mid=truth[n]
                dp,ds=ps-refp,ss-refs0
                alert=abs(dp)>.001 or abs(ds)>.0001
                assert math.isfinite(op['rse']) and op['rse']>=0
                store(dest/'fields'/(n+'.json'),dict(run=rid,field=n,metric_id=mid,
                      protocol=sha(dest/'protocol.json'),psnr=ps,ssim=ss,delta_psnr=dp,
                      delta_ssim=ds,alert=alert,wf_rse_sigma2=op.pop('rse'),**op))
                if idx%5==0 or alert or idx+1==len(pending):
                    print(rid,idx+1,n,round(time.time()-start,1),dp,ds,alert)
                del pred,feat,raw,gt
        del model,ck
    db.close()
if __name__=='__main__':
    run([int(x) for x in sys.argv[1:]])

