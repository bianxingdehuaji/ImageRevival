"""Read-only check of frozen score tables. No image processing or network imports."""
from pathlib import Path as P
import numpy as np, csv, json, hashlib, zlib, struct, sqlite3
root=P(__file__).resolve().parents[2]
a=root/P('output/Task4/PI_sLSSIM/archive_records');d=root/P('datasets/Task4');b=a/'v2_1_phase2_builder_b';c=b/'c38_dual';g=d/'external_v21b/argosim'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rd=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
j=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))

import math
s=j(c/'summary.json');pr=j(c/'protocol.json')
for k,v in j(c/'manifest.json').items():assert sha(c/k)==v
db=sqlite3.connect((root/'db/sim_experiments.db').as_uri()+'?mode=ro',uri=True)
for rid,w in pr['models_and_runs'].items():
 assert db.execute('select ckpt_path from sim_runs where run_id=?',(rid,)).fetchone()[0]==w['ckpt_path'] and sha(root/P(w['ckpt_path']))==w['ckpt_sha256']
db.close()
for f,meta in pr['files_sha256'].items():
 for key in ['raw','gt']:assert sha(d/'external_c38'/key/f)==meta[key+'_sha256']
r=rd(c/'seed_fields.csv');rp=rd(c/'replay_comparison.csv')
assert len(r)==len(rp)==len({(x['field'],x['source'],x['run_id']) for x in r})==144
diff=[]
for t,u in zip(r,rp):
 f=t['field'];w=pr['models_and_runs'][t['run_id']];assert w['model']==t['model'] and w['seed']==int(t['seed'])
 h=j(a/'c46_49_pilot/real'/(f+'.json'))['scores'][t['source']][t['model']][[42,123,2026].index(int(t['seed']))]
 idx=[42,123,2026].index(int(t['seed']))
 old=j(a/'c38/exchange'/(f+'.json'))['classic'][int(t['model']=='Aniso')][idx] if t['source']=='classic' else j(a/'c36/hifi_transfer'/(f+'.json'))[t['model'].lower()][idx]
 diff.append(np.array(old)-h)
 for i,k in enumerate(['hf15','hf22']):assert float(t[k+'_clipped'])==float(u['new_'+k+'_clipped'])==old[i] and float(u['diff_'+k])==0
print('144 pairs ok',np.count_nonzero(diff,axis=0),np.max(np.abs(diff),0))
dart={v['field']:v for v in rd(a/'v2_1_dart_c20_c38/c38_ccps_dart.csv')}
rows=rd(c/'fields.csv')
def check(x,z):
 n=len(x);cnt=sum(x>0);p=min(1,2*sum(math.comb(n,i) for i in range(min(cnt,n-cnt)+1))/2**n)
 ci=np.quantile(np.random.default_rng(42).choice(x,(10000,n)).mean(1),[.025,.975])
 loo=(x.sum()-x)/(n-1)
 assert np.allclose([x.mean(),np.median(x),*ci,p,min(loo),max(loo)],[z['mean'],z['median'],*z['ci95'],z['sign']['p_two_sided'],*z['loo_range']],rtol=0,atol=1e-12)
orders=[]
for mode in ['clipped','signed']:
 for all3 in [True,False]:
  tag='hf15_'+mode;z=s[tag+('_all_seeds' if all3 else '_no_s42_local')]
  y={}
  for m in z['hf15_means']['classic']:
   arr=[]
   for row in rows:
    f=row['field'];v=[]
    for n in ['classic','hifi']:
     k=n+'_'+m+'_'+tag
     x=float(dart[f][k]) if m=='DART' else np.mean([float(t[tag]) for t in r if t['field']==f and t['source']==n and t['model']==m and (all3 or t['seed']!='42')])
     if all3:assert abs(x-float(row[k]))<=5.01e-7
     v.append(x)
    arr.append(v)
   y[m]=np.array(arr).T;check(y[m][1]-y[m][0],z['hifi_minus_classic_gain'][m])
  if all3:orders.append(np.argsort(np.stack(list(y.values())),axis=0))
  for key,rec in z['pairwise_contrasts'].items():
   m,n=key.split('_minus_');x,h=y[m]-y[n]
   for val,name in [(x,'G_classic'),(h,'G_hifi'),(h-x,'I_hifi_minus_classic')]:check(val,rec[name])
   print(mode,all3,key,round((h-x).mean(),6),sum(h<x),sum((x>0)&(h<0)),sum((x<0)&(h>0)))
print([[rows[i]['field'] for i in np.where(v)[0]] for v in (orders[0]!=orders[1]).any(0)])
e=b/'argosim_eval';pr=j(e/'protocol.json');s=j(e/'summary.json')
r=rd(e/'profiles.csv')
assert len(r)==18 and len({(t['source'],t['run_id']) for t in r})==18
for x,y in zip(r,s['per_run_rows']):
 for k in x:assert str(y[k])==x[k]
for n,t in s['per_source_summary'].items():
 for m,q in t.items():
  group=[x for x in r if x['model']==m and x['source']==n]
  assert len(group)==3
  for x,y,eps in [('wf_rse_sigma2','wf_rse_mean',1.01e-6),('resolved_dip10_count','resolved_dip10_mean_across_seeds',.005),('resolved_dip20_count','resolved_dip20_mean_across_seeds',.005),('mean_dip_contrast','mean_dip_contrast_across_seeds',.000101)]:
   assert abs(np.mean([float(z[x]) for z in group])-q[y])<=eps
  v=q['mean_pred_ladder']
  print(n,m,[sum(i['dip_contrast']>=a for i in v) for a in [.05,.1,.15,.2,.25]],[(i['bar_idx'],i['spacing_px'],i['dip_contrast']) for i in v if i['spacing_px']])
k=pr['carriers_cyc_per_hr_px'];print('local-author',np.max(abs(np.array(k['local'])-k['author']))*1004)
print('DART',j(c/'summary.json')['hf15_signed_all_seeds']['hf15_means'])

assert pr['ckpt_sha256']=={k:v['ckpt_sha256'] for k,v in j(c/'protocol.json')['models_and_runs'].items()}
for row in r:
 w=j(c/'protocol.json')['models_and_runs'][row['run_id']]
 assert row['model']==w['model'] and int(row['seed'])==w['seed']
# Same-position table includes weak doublets. Missing separations are never zero distances.
series={'WF':s['wf_baseline_ladder']}
for source,models in s['per_source_summary'].items():
 for model,record in models.items():
  series[source+'_'+model]=record['mean_pred_ladder']
records=[]
for label,ladder in series.items():
 for idx,v in enumerate(ladder):
  assert idx==v['bar_idx'] and v['wf_center_x_px']==pr['wf_locked_bar_centers_px'][idx]
  detected=v['n_peaks_detected']>=2
  assert v['spacing_nm']==v['spacing_px']*pr['hr_px_nm']
  records.append(dict(series=label,bar_index=idx,x=v['wf_center_x_px'],peaks=v['n_peaks_detected'],
   measured_px=v['spacing_px'] if detected else '',measured_nm=v['spacing_nm'] if detected else '',
   dip=v['dip_contrast'],pass10=v['resolved_dip10'],pass20=v['resolved_dip20']))
p=a/'v2_1_phase2_master/positions.csv'
import io
buf=io.StringIO()
writer=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator='\n')
writer.writeheader()
writer.writerows(records)
if p.exists():
 assert p.read_text(encoding='utf8')==buf.getvalue()
else:
 with p.open('x',encoding='utf8',newline='') as stream:stream.write(buf.getvalue())

