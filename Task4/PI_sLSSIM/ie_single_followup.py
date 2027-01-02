"""Frozen detector sensitivity and bidirectional phase audit. Default read only."""
from pathlib import Path
import sys,json,sqlite3,hashlib
import numpy as np
root=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
base=root/'probesingle02'
p=root/sys.argv[1]
def load(f):
    return json.loads(f.read_text(encoding='utf8'))
def sha(q):
    return hashlib.sha256(q.read_bytes()).hexdigest()
pr=load(p/'protocol.json')
assert pr['script']==sha(Path(__file__).with_name('ie_phase_single.py'))
assert pr['old']==sha(base/'protocol.json')
def data(path):
    return [r for f in sorted(path.glob('b?_???.json')) for r in load(f)]
orig=data(base)
pos=orig[192:]
fam=np.array([r['meta']['family'] for r in pos])
bg=np.array([r['meta']['bg'] for r in pos])
loc=np.array([r['meta']['loc'] for r in pos])
bgn=np.array([r['meta']['bg'] for r in orig[96:192]])
def get(rows,keys):
    return np.mean([[z['det'][k] for z in rows] for k in keys],0).reshape(408,3,3,16)
def methods():
    for k in ['SIM','DC']:
        yield k,[k]
    for n,ids in pr['ids'].items():
        for s in ['front','front9','input3','rg5','linear','relu','native','out9']:
            yield n+'_'+s,[f'{i}_{s}' for i in ids]
def peak(a):
    b=abs(a).reshape(408,-1)
    return b.max(1),b.argmax(1)
def count(a,thr):
    v,arg=peak(a)
    fp=v[96:192]>thr
    det=v[192:]>thr
    hit=det&(arg[192:]%16==loc)
    return dict(th=float(thr),fp=int(fp.sum()),fp_texture=int(sum(fp&bgn.astype(bool))),
        det=int(sum(det)),loc=int(sum(hit)),xyz=[int(sum(hit&(fam==j))) for j in range(3)],
        far_texture=int(sum(hit&(fam==1)&(bg==1))),
        hits=np.where(hit)[0].tolist(),strict=int(sum(hit&(arg[192:]//48==fam))))
def test(a,thr):
    v,arg=peak(a)
    return dict(locked=count(a,thr),roc=count(a,np.sort(v[96:192])[-10]),
        blank_winner=np.bincount(arg[96:192]//48,minlength=3).tolist())
def compare(x,y):
    s=set(x['hits'])
    t=set(y['hits'])
    return [len(t-s),len(s-t),sum(bool(fam[j]==1) for j in t-s),sum(bool(fam[j]==1) for j in s-t)]
def store(name,data):
    f=p/name
    if f.exists():
        assert load(f)==data
    elif '--archive' in sys.argv:
        with f.open('x',encoding='utf8') as g:
            json.dump(data,g,allow_nan=False)
old=load(base/'summary.json')['methods']
analysis={}
for name,keys in methods():
    a=get(orig,keys)
    s=np.sqrt((a[:96]**2).mean((0,2,3)))
    adj=a/s[None,:,None,None]
    th=np.sort(peak(adj)[0][:96])[-9]
    raw=test(a,old[name]['locked']['th'])
    new=test(adj,th)
    for k,l in [('locked','locked'),('roc','10')]:
        for key in ['fp','loc','strict','detect']:
            assert raw[k]['det' if key=='detect' else key]==old[name][l][key]
    analysis[name]=dict(raw=raw,scaled=new,rms=s.tolist(),change=compare(raw['roc'],new['roc']))
    if '--phase' not in sys.argv:
        print(name,raw['blank_winner'],np.round(s/s[0],2),raw['roc']['loc'],'->',new['roc']['loc'],new['roc']['xyz'],new['roc']['far_texture'],'lock',new['locked']['fp'],new['locked']['loc'])
store('scale.json',analysis)
if '--phase' not in sys.argv:
    sys.exit()
newdata=data(p)
meta=load(p/'complete.json')
assert len(newdata)==408 and all(a['meta']==b['meta'] for a,b in zip(orig,newdata))
expected=[(meta['ids'][str(i)],s,*v) for z in newdata for i,s,*v in z['metrics']]
with sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True) as con:
    got=con.execute('SELECT run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics').fetchall()
assert len(expected)==len(got)==len(set(got))==2448 and set(expected)==set(got)
err=np.rad2deg(abs(np.array([z['err'] for z in newdata])))
print('DB exact',meta,'error deg mean, max, far',err.mean((0,2)),err.max((0,2)),err[192:][fam==1].mean((0,2)))
phase={}
for name,keys in list(methods())[2:]+[('simTwo',['simTwo']),('simAniso',['simAniso'])]:
    ref='SIM' if name.startswith('sim') else name
    raw=analysis[ref]['raw']
    a=get(newdata,keys)
    z=test(a,old[ref]['locked']['th'])
    diff=compare(raw['roc'],z['roc'])
    phase[name]=dict(new=z,change=diff,locked_change=compare(raw['locked'],z['locked']))
    print(name,'roc',raw['roc']['loc'],z['roc']['loc'],z['roc']['xyz'],z['roc']['far_texture'],'gain/lost all far',diff,'locked',z['locked']['fp'],z['locked']['loc'])
store('phase.json',phase)
