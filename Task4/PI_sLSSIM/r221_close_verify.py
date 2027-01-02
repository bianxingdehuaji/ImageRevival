"""Pure CPU validation. Creates the derived view only with --seal; never replaces files."""
from pathlib import Path
import argparse,hashlib,json,sqlite3
from collections import Counter
import numpy as np
import tifffile

P=Path(__file__).resolve().parents[2]
R=P/'output/Task4/PI_sLSSIM/archive_records/r221_look_back_II'
D=R/'closure_02'
DB=P/'db/sim_experiments.db'
T=P/'datasets/Task4'
FILES={}
SEAL=False

def check(ok,desc):
    if not ok:raise ValueError(desc)

def digest(p):
    with p.open('rb') as f:
        h=hashlib.file_digest(f,'sha256').hexdigest()
    FILES[p.relative_to(P).as_posix()]=h
    return h

def read(p):
    digest(p)
    return json.loads(p.read_text(encoding='utf8'))

def verify_output(p,x):
    text=json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1)
    if SEAL and not p.exists():
        with p.open('x',encoding='utf8') as f:f.write(text)
    check(json.loads(p.read_text(encoding='utf8'))==json.loads(text),p)
    if p.name!='manifest.json':digest(p)

def snapshot():
    """Capture local replay dependencies; never execute archived text."""
    import ast
    from importlib.metadata import version
    here=Path(__file__).resolve().parent
    todo=[here/n for n in ('r221_close_optics.py','r221_close_c23.py',
          'audit_weekly_report_suppl.py','r221_lb2_lb05_core.py','eval_c33_optics.py')]
    sources={}
    while todo:
        p=todo.pop()
        name=p.relative_to(P).as_posix()
        if name in sources:continue
        raw=p.read_bytes()
        sources[name]=dict(utf8=raw.decode('utf8'),sha=digest(p))
        for node in ast.walk(ast.parse(raw)):
            if isinstance(node,ast.Import):
                mods=[alias.name for alias in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:
                mods=[node.module]+[node.module+'.'+alias.name for alias in node.names]
            else:continue
            for mod in mods:
                root=mod.split('.')[0]
                if root in ['Task3','Task4','db']:
                    q=P/(mod.replace('.','/')+'.py')
                elif '.' not in mod:
                    q=here/(mod+'.py')
                else:continue
                if q.is_file():todo.append(q)
    for name,x in read(D/'c23/source.json').items():
        check(x==sources[name],name)
    verify_output(D/'dependencies.json',dict(sources=sources,versions={k:version(k) for k in
        ['numpy','scipy','torch','tifffile','scikit-image']}))

def c23(db):
    loc=D/'c23'
    meta=read(loc/'protocol.json')
    orig=R/'v1/lb05_c23_val16.json'
    check(meta['source']==digest(loc/'source.json') and meta['prev']==digest(orig),'C23 provenance')
    source=read(loc/'source.json')
    for name,item in source.items():
        check(hashlib.sha256(item['utf8'].encode()).hexdigest()==item['sha'],name)
    code=source['Task4/PI_sLSSIM/r221_lb2_lb05_core.py']['sha']
    for rid,ref in meta['weights'].items():
        p=P/db.execute('select ckpt_path from sim_runs where run_id=?',(rid,)).fetchone()[0]
        check(digest(p)==ref,rid)
    def mapping(path):
        rows=read(path)['rows']
        table={(r['field'],r['run_id']):r for r in rows}
        check(len(rows)==len(table)==96,path)
        return table
    old=mapping(orig)
    new=mapping(loc/'fresh.json')
    check(old.keys()==new.keys(),'C23 row keys')
    result=[]
    names=sorted({f for f,i in new})
    check(len(names)==16,'C23 fields')
    for f in names:
        img={k:hashlib.sha256(tifffile.imread(T/'val'/k/f).tobytes()).hexdigest() for k in ('raw','gt')}
        for i in (17,94,100,122,123,124):
            o=old[f,i]
            r=new[f,i]
            check(r['code_sha256']==code and r['ckpt_sha256']==meta['weights'][str(i)],(i,f))
            for k in ('arm','seed','raw_sha256','gt_sha256','ckpt_sha256','old'):
                check(r[k]==o[k],k)
            check(all(img[k]==r[k+'_sha256'] for k in img),f)
            sql=db.execute("select model_psnr,model_ssim from sim_metrics where run_id=? and sample_name=? and eval_split='val'",(i,f)).fetchone()
            for k,y,tol in zip(('psnr','ssim'),sql,(.001,.0001)):
                check(y==r['old'][k],(i,f,k))
                z=r['replay'][k]
                check(np.isfinite(z),k)
                result.append(dict(field=f,run=i,metric=k,sql_delta=z-y,
                   prior_delta=z-o['replay'][k],alert=abs(z-y)>tol))
    summary={}
    for k in ('psnr','ssim'):
        sel=[r for r in result if r['metric']==k]
        summary[k]={l:max(abs(r[l]) for r in sel) for l in ('sql_delta','prior_delta')}
    def effect(t,v):
        return np.array([np.mean([t[f,i][v]['psnr']-t[f,h][v]['psnr']
                  for i,h in [(17,122),(94,123),(100,124)]]) for f in names])
    delta=effect(new,'replay')
    stats=dict(max_abs=summary,alerts=sum(r['alert'] for r in result),
        source_sha=code,prior_sha=sorted({r['code_sha256'] for r in old.values()}),
        historical=float(effect(old,'old').mean()),prior=float(effect(old,'replay').mean()),
        fresh=float(delta.mean()),positive=int(sum(delta>0)),
        changed_direction=int(sum(np.sign(delta)!=np.sign(effect(old,'old')))),
        ci95=np.quantile(np.random.default_rng(42).choice(delta,(10000,16)).mean(1),[.025,.975]).tolist())
    verify_output(loc/'comparison.json',dict(summary=stats,rows=result))
    return stats

def optics(db):
    src=R/'review_01/optics.json'
    rows=read(src)['rows']
    check(len(rows)==len({r['metric_id'] for r in rows})==1224,'prior keys')
    needed={r['metric_id']:r for r in rows if r['wf_rse_sigma2'] is None}
    check(len(needed)==238,'coverage')
    summary={}
    for rid in [158,159,160,161,165,169,193]:
        path=D/str(rid)
        protocol=path/'protocol.json'
        meta=read(protocol)
        ckpt=P/db.execute('select ckpt_path from sim_runs where run_id=?',(rid,)).fetchone()[0]
        check(digest(ckpt)==meta['checkpoint'] and meta['run']==rid and meta['seed']==42,rid)
        check(meta['source']['optics.json']==digest(src),rid)
        for file,h in meta['source'].items():
            if file!='optics.json':check(digest(Path(__file__).with_name(file))==h,file)
        subset=[]
        for p in sorted((path/'fields').glob('*.json')):
            r=read(p)
            mid=r['metric_id']
            old=needed.pop(mid)
            f=r['field']
            check(rid==old['run']==r['run'] and f==old['field'] and r['protocol']==digest(protocol),p)
            sql=db.execute("select run_id,sample_name,model_psnr,model_ssim from sim_metrics where metric_id=? and eval_split='biosr4_val'",(mid,)).fetchone()
            check((rid,f)==sql[:2],mid)
            check(meta['input_hashes'][f]==[digest(T/'biosr4/val'/k/f) for k in ['raw','gt']],f)
            for k,y in zip(['psnr','ssim'],sql[2:]):
                check(r[k]-y==r['delta_'+k],p)
            check(r['alert']==(abs(r['delta_psnr'])>.001 or abs(r['delta_ssim'])>.0001),p)
            check(all(np.isfinite(r[k]) for k in ('wf_rse_sigma2','rsp','sr_frc','psnr','ssim')),p)
            check(r['wf_rse_sigma2']>=0 and ((r['model_fwhm_px'] is None)==(r['paired_profiles']==0)),p)
            old.update(origin='closure_02',wf_rse_sigma2=r['wf_rse_sigma2'],evidence=p.relative_to(P).as_posix(),alert=r['alert'])
            subset.append(r)
        check(len(subset)==34,rid)
        summary[str(rid)]=dict(arm=meta['arm'],mean_wf_rse=float(np.mean([r['wf_rse_sigma2'] for r in subset])),
            widths=sum(r['model_fwhm_px'] is not None for r in subset),alerts=sum(r['alert'] for r in subset),
            max_psnr=max(abs(r['delta_psnr']) for r in subset),max_ssim=max(abs(r['delta_ssim']) for r in subset))
    check(not needed and all(np.isfinite(r['wf_rse_sigma2']) for r in rows),'incomplete')
    verify_output(D/'optics_1224.json',dict(counts=dict(Counter(r['origin'] for r in rows)),rows=rows))
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    SEAL=parser.parse_args().seal
    check(digest(DB)=='1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643','DB drift')
    digest(Path(__file__).resolve())
    snapshot()
    with sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True) as db:
        db.execute('pragma query_only=on')
        result=dict(c23=c23(db),optics=optics(db))
    print(json.dumps(result,indent=1))
    verify_output(D/'summary.json',result)
    verify_output(D/'manifest.json',dict(sorted(FILES.items())))
    print('Verified hashes',len(FILES))

