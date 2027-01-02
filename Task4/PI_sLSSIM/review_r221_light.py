"""CPU only. No model, no new samples. Compare existing archive on subsequent runs."""
from pathlib import Path
import hashlib, json, sqlite3, csv, zipfile, io, sys, importlib.metadata as md
import numpy as np

root=Path(__file__).resolve().parents[2]
a=root/'output/Task4/PI_sLSSIM/archive_records'
dest=a/'r221_revision_light'
def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stat(y):
    d=y.mean(1)
    n=len(d)
    ci=np.quantile(d[np.random.default_rng(42).integers(n,size=(10000,n))].mean(1),[.025,.975])
    loo=(d.sum()-d)/(n-1)
    return dict(mean=float(d.mean()),ci=ci.tolist(),seeds=y.mean(0).tolist(),omit42=float(y[:,1:].mean()),
                loo=[float(loo.min()),float(loo.max())],negative=int((d<0).sum()),n=n)

sources={}
for pattern in ['AGENTS.md','HANDOVER.md','exam/prompt/*/*WEEKEND*','log/*weekend*R221.md','log/*Plan_C_C59*',
                'log/*cross_exam*R218.md','report/*Outline*md','report/*Style*md','report/C48_stats_candidate.zip',
                'db/*.db','Task4/PI_sLSSIM/exam_weekend_R221.py','output/Task4/PI_sLSSIM/archive_records/exam_weekend_R221/*']:
    for f in root.glob(pattern):
        if f.is_file(): sources[f.relative_to(root).as_posix()]=sha(f)
p=a/'exam_weekend_R221/statistics.json'
assert sha(p)=='d1f2509cbd333dd0986f637480f8542b77d69e00d0d68bad1833532feec476db'
s=read(p)
union={}
for name,n in [('weekend_review_R221',3049),('plan_c_R221',154)]:
    m=read(a/name/'manifest.json')
    assert len(m)==n
    for k,h in m.items():
        assert union.setdefault(k,h)==h and sha(root/k)==h,k
db=sqlite3.connect((root/'db/sim_experiments.db').as_uri()+'?mode=ro',uri=True)
refs={str(i):v.split('C56=')[-1] for i,v in db.execute("select run_id,loss_config from sim_runs where loss_config like '%C56=%'")}
weights={}
for arm,ids in s['runs'].items():
    for i,seed in zip(ids,[42,123,2026]):
        r=next(t for t in read(a/'plan_c_R221/runs.json')['SIM']['runs'] if t['run_id']==i)
        assert r['config']['seed']==seed and sha(root/r['ckpt_path'])==r['sha256']
        weights[str(i)]=[arm,seed,r['ckpt_path'],r['sha256'],'biosr4/train','biosr4/val']
db.close()
with zipfile.ZipFile(root/'report/C48_stats_candidate.zip') as z:
    rows=list(csv.DictReader(io.StringIO(z.read('fields.csv').decode('utf-8-sig'))))
    assert len(rows)==132 and len(set(r['cell'] for r in rows))==44
    replay=float(np.mean([float(r['hifi_Aniso_HF15'])-float(r['hifi_Two_HF15'])-float(r['classic_Aniso_HF15'])+float(r['classic_Two_HF15']) for r in rows]))
noise={}
for arm in s['runs']:
    x=np.array([[[read(a/'plan_c_R221'/split/(n+'.json'))['scores']['original'][k] for k in (arm,'Two')]
       for n in s['order']] for split in ['snr_low','snr_very_low']])
    assert x.shape==(2,16,2,3,6)
    z=x[:,:,0]-x[:,:,1]
    d=z[1]-z[0]
    if arm!='Two': np.testing.assert_allclose(d[:,:,0],s['additional'][arm]['each'],atol=1e-10)
    affine=-10*np.log10(1-x[...,2]**2)
    g=affine[:,:,0]-affine[:,:,1]
    rec=noise[arm]={}
    for tag,sl in [('pooled',slice(None)),('ccps',slice(8)),('mt',slice(8,None))]:
        rec[tag]=dict(absolute=x[:,sl,0].mean((1,2)).tolist(),vsTwo=z[:,sl].mean((1,2)).tolist(),
          D={k:stat(d[sl,:,i]) for i,k in [(0,'PSNR'),(3,'HF15'),(4,'HF22')]},
          change=stat(x[1,sl,0,:,0]-x[0,sl,0,:,0]),affine_gap=g[:,sl].mean((1,2)).tolist(),affine_D=stat((g[1]-g[0])[sl]))
    u=rec['pooled']
    print(arm,np.round([*np.array(u['absolute'])[:,0],*u['D']['PSNR']['ci'],u['affine_D']['mean'],u['D']['HF15']['mean'],u['D']['HF22']['mean']],5))
result=dict(inputs=sources,union=len(union),C48=replay,calibration_refs=refs,weights=weights,noise=noise,
            families=s['families'],python=sys.version,versions={k:md.version(k) for k in ['numpy','scipy','torch','tifffile']})
print(len(union),len(refs),replay,result['versions'])
f=dest/'audit.json'
if f.exists():
    assert read(f)==result
else:
    dest.mkdir(exist_ok=True)
    with f.open('x',encoding='utf8') as out: json.dump(result,out,allow_nan=False,ensure_ascii=False,indent=2)
