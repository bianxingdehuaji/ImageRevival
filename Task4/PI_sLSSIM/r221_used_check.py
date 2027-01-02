"""Read existing R221 records only. Run with assets first, then scores."""
from pathlib import Path
import sqlite3,json,sys,hashlib,subprocess,zipfile,re,xml.etree.ElementTree as ET
import numpy as np
import tifffile
P=Path(__file__).resolve().parents[2]
A=P/'output/Task4/PI_sLSSIM/archive_records'
D=A/'r221_used_evidence/v1'
T=P/'datasets/Task4'
DB=P/'db/sim_experiments.db'
db=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def j(f):return json.loads((A/f).read_text(encoding='utf-8-sig'))
def rows(path):return [j(f) for f in sorted((A/path).glob('*.json'))]
def save(name,v):
    D.mkdir(exist_ok=True,parents=True)
    p=D/(name+'.json')
    data=json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1,default=lambda x:x.tolist())
    if p.exists(): assert json.loads(data)==j(p),name
    else:
        with p.open('x',encoding='utf8') as f:f.write(data)
def snapshot():
    fs=[DB,DB.with_name('experiments.db'),*P.glob('report/*final_v2.*'),*P.glob('Task4/PI_sLSSIM/*.py'),*P.glob('report/*look_back*'),P/'AGENTS.md',*P.glob('exam/prompt/builder/*USED*'),*P.glob('log/*R221_master*'),*P.glob('log/*R221_exam_response*'),*P.glob('report/*Style*'),*A.parent.glob('presentation_figures/*.*')]
    return dict(hashes={p.relative_to(P).as_posix():sha(p) for p in sorted(fs)},git=subprocess.check_output(['git','status','--short'],cwd=P).decode().splitlines())
def assets():
    if not (D/'start.json').exists():save('start',snapshot())
    else:
        for key,value in j(D/'start.json')['hashes'].items():
            if not key.endswith('/r221_used_check.py'):assert sha(P/key)==value,key
    ref=j('plan_c_R221/identities.json')
    o={}
    for k in ['biosr4/train','train','biosr4/val','val','external_biotisr','external_c38']:
        assert set(ref[k])=={p.name for p in (T/k/'raw').glob('*.tif')}
        for name,r in ref[k].items():
            for typ in ('raw','gt'):
                assert hashlib.sha256(tifffile.imread(T/k/typ/name).tobytes()).hexdigest()==r[typ]
        o[k]=dict(n=len(ref[k]),cells=len(set(r['cell'] for r in ref[k].values())))
    for k in ['biosr4/train','train']:
        for q in ['val','biosr4/val']:
            for typ in ['raw','gt','cell']:
                vals={r[typ] for r in ref[k].values()}
                o[k][q+typ]=[n for n,v in ref[q].items() if v[typ] in vals]
    m=list((A/'c50_classic_aniso/cache').glob('*.json'))
    assert {j(f)['file'] for f in m}==set(ref['biosr4/train'])
    for f in m:
        r=j(f);n=r['file']
        assert sha(T/'biosr4/train/raw'/n)==r['raw'] and sha(A.parent/'_c50_classic_s42_cache'/(Path(n).stem+'.npy'))==r['sha']
    o['cache_matches']=len(m)
    ids=[17,94,100,122,123,124,136,152,153,139,156,157,140,143,144,138,141,142,173,195,197,219,221,220,167,192,196,168,194,198]
    hist={r['run_id']:r for r in j('plan_c_R221/runs.json')['SIM']['runs']}
    for i in ids:
        h=hist[i];p=db.execute('select ckpt_path from sim_runs where run_id=?',(i,)).fetchone()[0]
        assert p==h['ckpt_path'] and sha(P/p)==h['sha256']
        o[str(i)]={k:h[k] for k in ['model_name','ckpt_path','sha256','epochs','lr','loss_config','config']}
    save('assets',o)
    print('assets verified',len(ids),len(m))

if __name__=='__main__' and sys.argv[1]=='assets':assets()
