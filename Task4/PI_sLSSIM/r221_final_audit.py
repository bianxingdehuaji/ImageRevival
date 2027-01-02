"""R221 consolidated CPU audit. Default: verify only, no training or inference."""
from pathlib import Path
from PIL import Image
import argparse, csv, hashlib, io, json, math, posixpath, subprocess, sys, zipfile
import xml.etree.ElementTree as ET
import numpy as np

P=Path(__file__).resolve().parents[2]
A=P/'output/Task4/PI_sLSSIM/archive_records'
R=A/'r221_look_back_II'
V=R/'v1'
O=R/'final_03'
seeds=(42,123,2026)
hashes={}
summary=[]
detail=[]
examples={}

def check(ok,label):
    if not ok: raise ValueError(label)

def read(p):
    b=p.read_bytes()
    hashes[p.relative_to(P).as_posix()]=hashlib.sha256(b).hexdigest()
    return b

def data(p):
    return json.loads(read(p).decode('utf-8-sig'))

def put(name,value):
    p=O/name
    if isinstance(value,list):
        buf=io.StringIO()
        w=csv.DictWriter(buf,fieldnames=list(value[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(value)
        payload=buf.getvalue().encode('utf8')
    else:
        payload=json.dumps(value,indent=1,ensure_ascii=False,allow_nan=False,sort_keys=True).encode('utf8')
    if args.build and not p.exists():
        O.mkdir(exist_ok=True)
        with p.open('xb') as f:f.write(payload)
    check(p.read_bytes()==payload,name)
    if name!='manifest.json':read(p)

def add(group,version,label,names,x,m=1):
    x=np.asarray(x,dtype=float)
    n=len(names)
    check(x.shape==(n,3) and np.isfinite(x).all(),label)
    y=x.mean(1)
    for name,v,u in zip(names,x,y):
        detail.append(dict(group=group,version=version,contrast=label,field=name,
            seed42=v[0],seed123=v[1],seed2026=v[2],mean=u,no42=v[1:].mean(),
            sign=int(np.sign(u)),omit_field_mean=(y.sum()-u)/(n-1)))
    for tag,z in [('all',y),('no42',x[:,1:].mean(1))]:
        pos=int(sum(z>0));neg=int(sum(z<0));k=pos+neg
        p=min(1,2*sum(math.comb(k,j) for j in range(min(pos,neg)+1))/2**k) if k else None
        ci=np.quantile(np.random.default_rng(42).choice(z,(10000,n)).mean(1),[.025/m,1-.025/m])
        loo=(z.sum()-z)/(n-1)
        summary.append(dict(group=group,version=version,contrast=label,seeds=tag,n=n,
            mean=z.mean(),median=np.median(z),positive=pos,negative=neg,tie=n-k,
            exact_sign_p_raw=p,ci_level=1-.05/m,lo=ci[0],hi=ci[1],
            loo_min=loo.min(),loo_max=loo.max(),counter_to_mean='|'.join(f for f,v in zip(names,z) if v*z.mean()<0)))

def compute():
    for g,path,n,cell in [
        ('G1',R/'closure_02/c23/fresh.json',16,'052'),
        ('G2',V/'lb05_c41_44.json',44,'011'),
        ('G3',V/'lb05_c20_44.json',44,'015'),
        ('G4',V/'lb05_c52_34.json',34,None),
        ('G5',V/'lb04_c39_replay.json',16,None)]:
        rows=data(path)['rows']
        names=sorted({r['field'] for r in rows})
        ix={(r['field'],r.get('model',r.get('arm','')),r.get('cond',''),r['seed']):r for r in rows}
        check(len(ix)==len(rows) and len(names)==n,g)
        if cell:
            examples[g]=[r for r in rows if r['field'].startswith('Microtubules_Cell_'+cell+'_') and r['seed']==42]
        for v in ['old','replay']:
            def val(model,cond='',metric='hf15'):
                return np.array([[ix[f,model,cond,s][v][metric] for s in seeds] for f in names])
            def emit(label,x,m=1):add(g,v,label,names,x,m)
            if g=='G1':
                emit('Full9-DC3 PSNR',val('Full9','','psnr')-val('DC3','','psnr'))
            if g=='G2':
                for mode in ('reverse','compensate'):
                    emit('original-'+mode+' HF15',val('','original')-val('',mode))
            if g=='G3':
                x,y=[val(m,'hifi')-val(m,'classic') for m in ('Aniso','Two')]
                emit('Aniso HiFi-Classic HF15',x)
                emit('Two HiFi-Classic HF15',y)
                emit('C20 I HF15',x-y)
                c=val('Aniso','classic').mean(1)-val('Two','classic').mean(1)
                h=val('Aniso','hifi').mean(1)-val('Two','hifi').mean(1)
                check([sum((c>0)&(h<0)),sum((c<0)&(h>0)),sum((x.mean(1)>0)&(y.mean(1)>0))]==[32,1,42],v)
            if g=='G4':
                q={}
                for src in ['classic','triad','hifi']:
                    q[src]=val('C50',src,'psnr')-val('Aniso',src,'psnr')
                    emit('C50-Aniso '+src+' PSNR',q[src])
                effect=q['classic']-q['triad']
                emit('C52 I PSNR',effect)
                sub=[i for i,f in enumerate(names) if f.startswith('ER_')]
                add(g,v,'C52 I PSNR ER',[names[i] for i in sub],effect[sub])
            if g=='G5':
                for k in rows[0][v]:
                    emit('C39 MW-S50 '+k,val('mw_no_hf_retrain','',k)-val('single_w050_retrain','',k),
                         1 if k.endswith('_new') else 3)
    ext=[data(p) for p in sorted((A/'c43/fields').glob('*.json'))]
    ext=[r for r in ext if r['group']=='original']
    check(len(ext)==16 and names==[r['name'] for r in ext],'C43')
    v=np.array([r['scores'] for r in ext])
    for i,k in enumerate(['PSNR','SSIM','Pearson','HF15','HF22']):
        add('G5','C43 original other draws','C43 MW-S50 '+k,names,(v[:,:,0,:,i]-v[:,:,1,:,i]).mean(1))
    q=data(R/'review_01/selection.json')
    names=[r['field'] for r in q]
    records=[data(A/'c46_49_pilot/real'/(f+'.json')) for f in names]
    check(len(q)==44 and all(r['choice']=='triad' for r in records),'C49')
    for m in ('Two','Aniso'):
        def vector(r,src):return np.asarray(r['scores'][src][m])[:,0]
        for baseline in ['triad','hifi']:
            add('G6','C49',m+' chosen-'+baseline+' HF15',names,
                [vector(r,r['choice'])-vector(r,baseline) for r in records])
    gratings={}
    for m,ids in [('Full9',[136,152,153]),('FullStem',[139,156,157]),('EqFullStem',[140,143,144])]:
        hits=[];margin=[]
        for rep in range(3):
            rec=data(A/f'c33/grating_match1_blind1_rep{rep}.json')['rows']
            check(len(rec)==24,'pairs')
            scores=[[r['scores'][str(i)] for r in rec] for i in ids]
            hits.append([sum(z['hit'] for z in row) for row in scores])
            margin.append([float(np.mean([z['margin'] for z in row])) for row in scores])
        gratings[m]=dict(ids=ids,hits=hits,margin=margin,mean=float(np.mean(margin)))
    put('gratings.json',gratings)
    put('summary.csv',summary)
    put('fields.csv',detail)

def figures():
    z=zipfile.ZipFile(io.BytesIO(read(next((P/'report').glob('*final_v2.pptx')))))
    pages=len(ET.fromstring(z.read('ppt/presentation.xml')).find('{*}sldIdLst'))
    cards=data(V/'lb08_figure_provenance.json')['figure_cards']
    slots=set()
    for i in range(1,pages+1):
        for rel in ET.fromstring(z.read(f'ppt/slides/_rels/slide{i}.xml.rels')):
            if rel.get('Type').endswith('image'):
                slots.add(str(i)+' '+posixpath.normpath('ppt/slides/'+rel.get('Target')))
    check(pages==19 and len(slots)==15 and slots=={r['slot'] for r in cards},'slides')
    for r in cards:
        f=r['source_file']
        p=next(x/f for x in [A.parent/'presentation_figures',A.parent/'r221_experiment_figures',A.parent] if (x/f).exists())
        im=Image.open(io.BytesIO(read(p)))
        check(hashes[p.relative_to(P).as_posix()]==r['source_sha256'],f)
        if r['crop_box']:im=im.crop(r['crop_box'])
        embedded=Image.open(io.BytesIO(z.read(r['slot'].split()[1])))
        for img in (im,embedded):
            check(list(img.size)==r['size_px'] and hashlib.sha256(img.convert('RGB').tobytes()).hexdigest()==r['rgb_sha256'],f)
        if f[:2] in ['p2','p3','p4','p6','p7']:
            r['pixel_verifiable_note']='No archived float prediction. RGB identity only.'
        r['matched_score_group']={'p2':'G1','p6':'G2','p7':'G3'}.get(f[:2])
    check([len(examples[g]) for g in ('G1','G2','G3')]==[2,3,4],'selected cases')
    put('figure_check.json',dict(n_slides=pages,n_slots=len(slots),cards=cards,representatives=examples))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    args=parser.parse_args()
    for name in ['r221_lb2_reconcile.py','r221_close_verify.py']:
        subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).with_name(name))],cwd=P,check=True,stdout=subprocess.DEVNULL)
    compute()
    figures()
    for p in [Path(__file__).resolve(),R/'review_01/manifest.json',R/'closure_02/manifest.json',
              V/'package/manifest_sha256.json',A/'r221_R/families_full_and_no_s42.csv',
              A/'r221_used_evidence/v1/sensitivity.json', A.parent/'presentation_figures/INDEX.md',
              P/'report/2026-12-29_R221_reconciled_ledger.md',P/'report/2026-12-29_R221_final_ledger.md',O/'INDEX.md']:
        read(p)
    for name,h in data(V/'package/manifest_sha256.json').items():
        read(P/name)
        check(hashes[name]==h,name)
    put('manifest.json',hashes)
    print(len(summary),'summary rows,',len(detail),'field contrasts, 19 pages, 15 images,',len(hashes),'hashes')

