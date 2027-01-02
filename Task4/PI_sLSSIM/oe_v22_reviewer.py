"""OE R02/R04. Read frozen files only, emit JSON to stdout."""
from pathlib import Path
import hashlib, json, csv, itertools
import numpy as np
import tifffile
from scipy.stats import spearmanr

root = Path(__file__).resolve().parents[2]
a = root/'output/Task4/PI_sLSSIM/archive_records'
v = a/'v2_2_master'
def read(p):
    return json.loads(p.read_text('utf-8-sig'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
seal = read(v/'seal.json')
manifest = {r['file']: r for r in read(a/'c34_review/external.json')['manifest'] if r['c20']}
rows = [read(p) for p in (a/'c46_49_pilot/real').glob('*.json')]
data = {r['file']:r for r in rows if r['split']=='C20'}
geo = read(v/'geometry.json')
names = sorted(data)
assert len(rows)==76 and len(names)==44 and data.keys()==manifest.keys()==geo.keys()==seal['raw'].keys()
for f in names:
    name = f+'.json'
    cl = read(a/'c36/reverse'/name)
    tr = read(a/'c36'/name)['half']
    bridge = a/'c44_oe_bridge/C20'/name
    assert data[f]['source']==sha(bridge)
    assert data[f]['k']['classic']==cl['classic_k'] and data[f]['k']['triad']==tr['k']
    for model in ['Two','Aniso']:
        for src,entry in [('classic',cl),('triad',tr)]:
            assert data[f]['scores'][src][model]==entry[model.lower()]
    for m,scores in data[f]['scores']['hifi'].items():
        assert scores==read(bridge)['scores']['original'][m]
    for key in ('raw','gt'):
        p = root/'datasets/Task4/external_biotisr'/key/f
        assert sha(p)==seal['raw'][f][key]
        assert hashlib.sha256(tifffile.imread(p).tobytes()).hexdigest()==manifest[f][key+'_sha']
for w in seal['weights'].values():
    assert sha(root/w['ckpt_path'])==w['ckpt_sha256']
p1 = [read(p) for p in (v/'p1').glob('*.json')]
ix = {(r['field'],r['source'],r['model'],r['seed']):r for r in p1}
with (v/'fields.csv').open(encoding='utf-8-sig') as file:
    tab = list(csv.DictReader(file))
assert len(ix)==len(p1)==528 and len(tab)==176
for r in p1:
    w = seal['weights'][str(r['run'])]
    assert (w['model'],w['seed'])==(r['model'],r['seed'])
    assert [d[0] for d in r['k_phase_coh']]==geo[r['field']][r['source']]['k']
for t in tab:
    for h,m in itertools.product('01',['Two','Aniso']):
        z = [ix[t['field'],'H'+h,m,s]['scores'][t['ref']][int(t['band']=='22')] for s in (42,123,2026)]
        assert abs(np.mean(z)-float(t[m+h]))<1e-10
        assert data[t['field']]['k']['hifi']==geo[t['field']]['H0']['k']
models = ['Two','Aniso','MW_no_hf','Full_MW']
sources = ['classic','triad','hifi']
X = np.array([[[data[f]['scores'][s][m] for m in models] for s in sources] for f in names])
assert X.shape==(44,3,4,3,2) and np.isfinite(X).all()
Y = X.mean(axis=3)[:,:,:,0]
tt = {t['field']:t for t in tab if t['band']=='15' and t['ref']=='clipped'}
def d60(k):
    y,x = np.array(k).T
    angles = np.sort(np.degrees(np.arctan2(y,x))%180)
    return float(max(abs(np.diff(np.r_[angles,angles[0]+180])-60)))
out = dict(max_H0_delta=np.max(abs(Y[:,2,:2]-np.array([[float(tt[f][m+'0']) for m in models[:2]] for f in names])),axis=0).tolist(), contrasts={}, transfers={})
for h in ['H0','H1','TriadCheck']:
    d = np.array([d60(geo[f]['H1' if h=='H1' else 'H0']['k']) for f in names])
    if h=='H0':
        locked = d<=5
    g,b = Y[:,0,1]-Y[:,0,0],Y[:,2,1]-Y[:,2,0]
    if h=='H1':
        b = np.array([float(tt[f]['G1']) for f in names])
    if h=='TriadCheck':
        g,b = (Y[:,i,2]-Y[:,i,0] for i in [1,2])
    for label,mask in [('all',d>=0),('locked',d<=5),('other',d>5)]:
        x,y = g[mask],b[mask]
        out['contrasts'][h+'_'+label] = dict(n=len(x),Gsource=x.mean(),Gtarget=y.mean(),I=(y-x).mean(),PN=int(sum((x>0)&(y<0))),NP=int(sum((x<0)&(y>0))),positive_I=int(sum(y>x)),rho=float(spearmanr(d[mask],y-x).statistic))
old = read(a/'r221_lightweight_closure/lightweight_closure_summary.json')['c20_attribution_and_regret']
for size,key in [(2,'2model_Two_vs_Aniso'),(4,'4model_pool')]:
    for group,mask in [('all_44',np.ones(44,bool)),('locked_17',locked)]:
        for i,j in itertools.permutations(range(3),2):
            path = 'select_'+sources[i]+'__deploy_'+sources[j]
            ref = old['p1d_decision_regret_'+key][group][path]
            x,y = Y[mask,i,:size],Y[mask,j,:size]
            s,t = [z.mean(0).argmax() for z in (x,y)]
            si,ti = [(z.sum(0)-z).argmax(1) for z in (x,y)]
            ids = np.arange(len(x))
            delta = y[ids,si]-y[ids,ti]
            result = dict(selected_model=models[s],deploy_optimal_model=models[t],fixed_group_regret_hf15=(y[:,s]-y[:,t]).mean(),loo_out_of_sample_regret_hf15=delta.mean(),loo_suboptimal_fields=int(sum(delta<0)),vs_per_field_oracle_hf15=(y[:,s]-y.max(1)).mean())
            for k,val in result.items():
                assert val==ref[k] if isinstance(val,str) else abs(val-ref[k])<1e-10,(k,val,ref[k])
            result['fold_changes'] = int(sum((si!=s)|(ti!=t)))
            out['transfers'][str(size)+'_'+group+'_'+path] = result
print(json.dumps(out,indent=2))
