"""Read-only static protocol review. No data generation, inference or fitting."""
from pathlib import Path as P
import csv,json,numpy as np,hashlib,sqlite3
if not __debug__: raise RuntimeError("Assertions must be enabled")
root=P(__file__).resolve().parents[2]
a=root/'output/Task4/PI_sLSSIM/archive_records/v2_3_builder_b'
j=lambda p:json.loads(p.read_text('utf-8-sig'))
rd=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
m=j(a/'sha256_manifest.json')
sha=lambda p:hashlib.sha256((root/p).read_bytes()).hexdigest()
assert sha(a/'sha256_manifest.json')=='8c61509e20be3cc2bb99683e9e973dcfa57353471ded2a0c99297f58cac7877a'
assert len(m)==13 and all(sha(p)==v for p,v in m.items())
print(sha(a/'sha256_manifest.json'))
db=sqlite3.connect((root/'db/sim_experiments.db').as_uri()+'?mode=ro',uri=True)
print(db.execute('select count(*),max(run_id) from sim_runs').fetchone())
w=j(a.parent/'v2_2_master/seal.json')['weights']
for i in [138,141,142,173,195,197]:
 p=db.execute('select ckpt_path from sim_runs where run_id=?',(i,)).fetchone()[0]
 assert sha(p)==w[str(i)]['ckpt_sha256']
print('six weights OK')
o=a.parent/'v2_3_reviewer_121'
for path in o.glob('*.csv'):
 rows=list(csv.reader(path.open(encoding='utf8')))
 original=list(csv.reader((a/path.name).open(encoding='utf8')))
 n=len(rows[0])
 assert rows==[r[:n-1]+[','.join(r[n-1:])] for r in original]
 assert all(len(r)==n for r in rows)
r35=rd(o/'interventions_v1_2_expanded_35.csv');r26=rd(o/'prediction_conditions_26.csv')
assert len(r35)==len({r['cond_id'] for r in r35})==35
assert len(r26)==len({r['cond_id'] for r in r26})==sum(int(r['is_prediction_condition']) for r in r35)==26
for l,r in zip([v for v in r35 if v['is_prediction_condition']=='1'],r26):
 assert all(l[k]==r[k] for k in (l.keys() & r.keys())-{'notes',None}),(l,r)
k=np.array([.176,.088,-.088])*1j+np.array([0,.15242047,.15242047])
t=2*np.arcsin(.005)
print('v1.2 old convention, expected negative:',np.rad2deg(np.angle(np.exp(-1j*t))))
def rotate_yx(yx,angle):
 y,x=np.asarray(yx,dtype=np.float64).T
 return np.column_stack([y*np.cos(angle)+x*np.sin(angle),x*np.cos(angle)-y*np.sin(angle)])
X=[];B=[]
for idx in range(18):
 for r in r26:
  id=r['cond_id'];group=int(id[4:6]);val=float(r['signed_value_nominal']);u=np.zeros(3)
  if group in (1,4,7):u[idx%3]=val
  if group in (2,5):u[(ord(id[-1])-97)//2]=val
  if group in (9,10):u[:]=val
  if group in (11,12):u[:2]=[val,-val]
  assert np.count_nonzero(u)==int(r['n_perturbed_axes'])
  ty=r['perturbation_type'];q=k.copy();ph=np.zeros(3)
  if ty=='angle':
   theta=np.deg2rad(u)
   if group in (1,2,10):
    eta=.01 if group==1 else .02
    theta=np.sign(u)*2*np.arcsin(eta/2)
   yy,xx=rotate_yx(np.column_stack([k.imag,k.real]),theta).T
   q=xx+1j*yy
   assert max(abs(np.angle(q/k)-theta))<1e-14
   assert max(abs(np.rad2deg(np.angle(q/k))-u))<1e-12
  if ty=='radius':q*=1+u/100
  if ty=='phase':ph=u
  dr=abs(q)-abs(k);dk=abs(q-k)
  X.append([dr.mean(),abs(dr).mean(),np.sqrt(np.maximum(0,dk**2-dr**2)).mean(),dk.std(),(1-np.cos(ph)).mean(),np.angle(q/k).mean(),np.sin(ph).mean()])
  B.append([np.count_nonzero(u),['radius','angle','phase'].index(ty),np.linalg.norm(np.r_[dk,1-np.cos(ph)])])
for rows in (X[:26],X,B[:26],B):
 M=np.array(rows)
 assert np.linalg.matrix_rank(M-M.mean(0))==M.shape[1]
 assert np.diag(np.linalg.inv(np.corrcoef(M.T))).max()<10
 print(len(rows),np.linalg.matrix_rank(M-M.mean(0)),np.diag(np.linalg.inv(np.corrcoef(M.T))).round(6))

db.close()
for name,digest in j(o/'review_sha.json').items(): assert sha(name)==digest,name
print('PASS: static checks only')
