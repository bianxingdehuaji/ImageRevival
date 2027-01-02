"""Phase 0-R approved one-shot, native pipelines, 48 full stacks. No image writes."""
from pathlib import Path
import time
import json
import sys
import zlib
from hashlib import sha256
from ie_phase0r_review import base,arc,mrc,read
from audit_c44_bridge import model,source,predict,b,c,spectrum,cosine,torch,np,tifffile
from eval_c33_optics import optical,db

PROJECT_ROOT = Path(__file__).resolve().parents[2]
d = base/'BioSR_All/F-actin'
p = arc/'innovation_ie/signalr4801'
groups = {'Aniso':[173,195,197],'Two':[138,141,142]}
levels = {'Aniso':3,'Two':4}
# Figshare 13264793, file 25944599 ZIP central directory, CRC32 in 03/04/GT order.
crcs = [[138210273,1828893907,3996281876],
        [325641500,3057679095,591447526],
        [1412820754,2765223486,2157148268],
        [2013987421,3056154078,2872192666],
        [2288427494,3473721531,1344871710],
        [808039611,3593578273,3499453702],
        [1501909055,819953966,470285542],
        [1511467561,509592730,1450390985]]


def save(name,data):
    s = json.dumps(data,allow_nan=False,indent=2)
    with (p/name).open('x',encoding='utf8') as f:
        f.write(s)


def check():
    files = {}
    def tag(f):
        val = sha256(f.read_bytes()).hexdigest()
        files[f.relative_to(PROJECT_ROOT).as_posix()] = val
        return val
    assert tag(PROJECT_ROOT/'log/2027-01-02_Task4_IE_NI_phase0r.md')=='fe13f9be8b113b94424dac049f013ce439f0937c8e3cac07d9c985f2c4a9beff'
    mf = arc/'c44_oe_bridge/manifest.json'
    assert tag(mf)=='ef30b71eab44ddac880701174ee530386508ee69696b563c0b7b12107855a602'
    old = arc/'innovation_ie/contexti101/protocol.json'
    assert tag(old)=='ca6c966725ebf3494df3a80dc7a1a6f37e11c6193cc2ef9b0c6bd9321a077cf6'
    for file,h in read(old)['code'].items():
        assert tag(Path(__file__).with_name(file))==h,file
    for f in [__file__,'ie_phase0r_review.py']:
        tag(Path(__file__).with_name(Path(f).name))
    for f in ['Task4/prepare_c27_biosr4.py','db/sim_experiment_db.py']:
        tag(PROJECT_ROOT/f)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    for key,ids in groups.items():
        for rid,seed in zip(ids,[42,123,2026]):
            meta = read(mf)['models'][str(rid)]
            f = source(rid)[1]
            assert tag(f)==meta['sha'] and f.samefile(PROJECT_ROOT/meta['path'])
            ck = torch.load(f,map_location='cpu',weights_only=True)
            assert ck['seed']==seed==meta['seed']
            assert ck['arm']==meta['arm']=={'Aniso':'aniso_diff_wiener','Two':'sim_demod_rcan'}[key]
    train = sorted((base/'biosr4/train/raw').glob('*.tif'))
    assert len(train)==582
    assert {f.name for f in train if f.name.startswith('Factin')}=={
        f'Factin_Cell_{i:03d}_level_{j:02d}.tif' for i in range(1,44) for j in [2,5,8]}
    def checked(f,crc):
        assert zlib.crc32(f.read_bytes())==crc,f
        tag(f)
        return mrc(f)
    refs = {k:checked(d/f'GT_all_{k}.mrc',crc)[43:] for k,crc in zip('ab',[4267145124,1604974887])}
    assert all(v.shape==(8,1004,1004) for v in refs.values())
    raw = {}
    for i in range(44,52):
        cell = d/f'Cell_{i:03d}'
        gt = checked(cell/'SIM_gt.mrc',crcs[i-44][2])
        assert np.array_equal(gt,refs['a'][i-44])
        name = f'Factin_Cell_{i:03d}_level_04.tif'
        assert np.array_equal(gt,tifffile.imread(base/'biosr4/val/gt'/name))
        for j in [3,4]:
            x = checked(cell/f'RawSIMData_level_{j:02d}.mrc',crcs[i-44][j-3])
            assert x.shape==(9,502,502)
            if j==4:
                assert np.array_equal(x,tifffile.imread(base/'biosr4/val/raw'/name))
            raw[i,j] = x
            u = x.mean(0)
            for ref in refs.values():
                v = ref[i-44].reshape(502,2,502,2).mean((1,3))
                corr = np.fft.ifft2(np.fft.fft2(u-u.mean())*np.fft.fft2(v-v.mean()).conj()).real
                assert np.isfinite(corr).all() and corr.argmax()==0
    assert len({sha256(x.tobytes()).digest() for x in raw.values()})==16
    return dict(groups=groups,levels=levels,seeds=[42,123,2026],budget=48,
                criterion='both PSNR and HF22 on both files, seed means, all eight cells',
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),sha256=files),raw,refs


@torch.inference_mode()
def run():
    start = time.time()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    meta,raw,refs = check()
    nets = {rid:model(rid).eval() for ids in groups.values() for rid in ids}
    p.mkdir(exist_ok=False)
    save('protocol.json',meta)
    rows = []
    for i in range(44,52):
        targets = {k:c.norm_gt_01(v[i-44]) for k,v in refs.items()}
        truth = {k:spectrum(v)[1] for k,v in targets.items()}
        cell = []
        for key,ids in groups.items():
            x = raw[i,levels[key]]
            feat = (np.repeat(b.sim_demod_generic(x)[None],9,0) if key=='Two'
                    else c.compute_aniso_diff_wiener_9ch(x,known_carriers_cyc_hr=None))
            assert np.isfinite(feat).all()
            for rid in ids:
                pred = predict(nets[rid],feat)
                assert pred.shape==(1004,1004) and np.isfinite(pred).all()
                band = spectrum(pred)[1]
                row = dict(i=i,method=key,run=rid,level=levels[key],scores={})
                for k,y in targets.items():
                    ps,ss = c.compute_psnr_ssim(pred,y)
                    hf = float(cosine(band,truth[k]))
                    aux = optical(pred,y,x)
                    row['scores'][k] = dict(psnr=float(ps),hf22=hf,ssim=float(ss),
                        nrmse=float(np.sqrt(np.mean((pred-y)**2))/np.ptp(y)),rse=aux['rse'],
                        fw=aux['model_fwhm_px'],gw=aux['gt_fwhm_px'])
                cell.append(row)
        save(f'cell{i}.json',cell)
        rows.extend(cell)
        print(i,len(rows),flush=True)
    assert len(rows)==48
    dest = p/'eval.db'
    db.init_sim_db(db_path=dest)
    mapping = {}
    for rid in nets:
        mapping[rid]=db.log_sim_run(f'{p.name}_{rid}',task_tag='Task4',
            loss_config=f'run_type=eval_only;parent={rid};R48=dual_reference',
            ckpt_path=source(rid)[1].relative_to(PROJECT_ROOT).as_posix(),db_path=dest)
    for row in rows:
        name = "Factin_Cell_%03d_level_%02d.tif"%(row['i'],row['level'])
        for k,v in row['scores'].items():
            db.log_sim_metric(mapping[row['run']],name,v['psnr'],v['ssim'],model_nrmse=v['nrmse'],
                eval_split=p.name+'_'+k,model_fwhm_px=v['fw'],gt_fwhm_px=v['gw'],
                squirrel_rse=v['rse'],db_path=dest)
    save('complete.json',dict(ids=mapping,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__' and __debug__:
    if sys.argv[1:]==['preflight']:
        print(len(check()[0]['sha256']))
    elif sys.argv[1:]==['run']:
        run()
