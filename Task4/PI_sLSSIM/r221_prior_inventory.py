"""Read-only R221 planning checks. No image formation, parameter fitting or inference."""
from pathlib import Path
import numpy as np, json, hashlib, zipfile
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'datasets/Task4/external_c53'
B=ROOT/'output/Task4/PI_sLSSIM/archive_records/c53_bsim'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
fields=[]; support=[]; guess=[]
with zipfile.ZipFile(next(D.glob('*.zip'))) as z:
 for key,m in sorted(read(B/'inputs.json').items()):
  attrs=json.loads(z.read(m['prefix']+'/.zattrs'))
  assert (attrs['dx'],attrs['dy'],attrs['na'],attrs['wavelength'])==(.065,.065,1.3,.68)
  for u,v in [('frqs_guess','guess'),('frqs','frqs'),('phases','phases'),('roi','roi')]:
   assert np.allclose(attrs[u],m[v])
  f=B/'fields'/(key+'.json'); r=read(f); t=read(B/'support'/f.name)
  assert r['sha']==sha(D/'raw'/(key+'.tif'))==m['sha256'] and t['source']==sha(f)
  assert r['runs']['Two']==[138,141,142] and r['runs']['Aniso']==[173,195,197]
  fields.append(r);support.append(t);guess.append(np.array(m['guess'])[:,::-1]*.065/2)
assert len(fields)==8
k=lambda tag:np.array([r['k'][tag] for r in fields])
for tag in ['local','adapted','classic','hifi','signed']:
 x=k(tag); y=np.array(guess)
 dist=np.linalg.norm(x-k('signed'),axis=2)*512
 print(tag,'signed median,max',np.median(dist),dist.max(),'outside',np.sum(np.max(abs(x-y),axis=2)*512>4.00001))
print('local-adapted',np.percentile(np.linalg.norm(k('local')-k('adapted'),axis=2)*512,[50,100]))
print('ref band Gclassic Ghifi Glocal Gadap I(adap-local) flips; fields first then support')
for rows,bands in [(fields,[0,1]),(support,[0,1])]:
 for band in bands:
  for ref in ['wiener','fista']:
   def g(tag):
    q=np.array([[[v[ref][band] for v in r['scores'][tag][model]] for model in ['Two','Aniso']] for r in rows])
    return (q[:,1]-q[:,0]).mean(1)
   u,v=g('local'),g('adapted')
   print(ref,band,*(round(y,7) for y in [g('classic').mean(),g('hifi').mean(),u.mean(),v.mean(),(v-u).mean()]),sum(u*v<0))
   w=g('author')
   print('author G, author-local I, flips',w.mean(),(w-u).mean(),sum(u*w<0))
print('local vs author within 4 per coordinate, opposite',np.sum(np.max(abs(k('local')-k('author')),axis=2)*512<=4.00001),np.sum(np.sum(k('local')*k('author'),axis=2)<0))
assert np.all(np.max(abs(k('author')-np.where((k('local')*guess).sum(2,keepdims=True)>0,guess,-np.array(guess))),axis=2)*512<=4.00001)
for tag in ['local','adapted','author','signed']:
 x=k(tag); y=np.array(guess)
 print(tag,'outside allowing sign',np.sum(np.minimum(np.max(abs(x-y),2),np.max(abs(x+y),2))*512>4.00001),'opposite',np.sum((x*y).sum(2)<0))
print('coverage',np.mean([s['coverage'] for s in support],0))
A=B.parent
rows=[r for r in (read(f) for f in sorted((A/'c46_49_pilot/real').glob('*.json'))) if r.get('split')=='C20']
c19=set(range(1,56,6))
assert {int(r['file'].split('_')[2]) for r in rows}==set(range(1,56))-c19-{54} and len(rows)==44
for tag in ['hifi','triad']:
 for axis in range(3):
  x=np.array([r['k'][tag][axis] for r in rows])*1004
  assert np.all(np.linalg.norm(x,axis=1)>6)
  y=np.vstack([x,-x])
  # A closed 8 by 8 square can slide until its two lower edges touch points.
  # Opposite copies cannot both fit because their separation exceeds the diagonal.
  count=max(np.sum((y[:,0]>=p)&(y[:,0]<=p+8)&(y[:,1]>=q)&(y[:,1]<=q+8)) for p in y[:,0] for q in y[:,1])
  print(tag,axis+1,'upper bound',count,'radii',np.percentile(np.linalg.norm(x,axis=1),[0,50,100]))
print('C19 raw files',sum((D.parent/'external_biotisr/raw'/f'Microtubules_Cell_{i:03}_level_02.tif').is_file() for i in c19))
print('C19 hifi records',sum((A/'c35/hifi'/f'Microtubules_Cell_{i:03}_level_02.tif.json').is_file() for i in c19))
