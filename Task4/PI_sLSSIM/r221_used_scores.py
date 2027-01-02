"""R221 read-only score and rendering audit. No model calls."""
from r221_used_check import *
from collections import Counter
import pymupdf as fitz
from PIL import Image
import io,csv,math,posixpath
assets=j(D/'assets.json')
def stat(x,m=1):
    x=np.asarray(x);n=len(x)
    y=np.random.default_rng(42).choice(x,(10000,n)).mean(1)
    return dict(n=n,mean=x.mean(),ci=np.quantile(y,[.025/m,1-.025/m]),wins=sum(x>0),ties=sum(x==0),loo=[((x.sum()-x)/(n-1)).min(),((x.sum()-x)/(n-1)).max()])
def axis(r,bs=False):
    name=r['key' if bs else 'file']
    path=name+('.tif.json' if bs else '.json')
    scale=512 if bs else 1004
    if bs:
        pa=j('c53_bsim/params/'+path)['default'];pk=r['peaks']['hifi']
    else:
        hi=j('c36/hifi_transfer/'+path);pk=hi['sign_peaks']
        pa=j(('c35/hifi/' if name.startswith('Micro') else 'c38/hifi/')+path)['params']
        src=j(('c36/reverse/' if name.startswith('Micro') else 'c38/exchange/')+path)
        np.testing.assert_array_equal(src['classic_k'],r['k']['classic'])
        np.testing.assert_array_equal(hi['k'],r['k']['hifi'])
        tri=j('c36/'+path)['half']['k'] if name.startswith('Micro') else src['triad_k']
        np.testing.assert_array_equal(tri,r['k']['triad'])
    prior=np.array([[178.5,16],[103,-146],[-76,-162.5]])*scale/1004
    result=[]
    for i,(c,h,peak,param) in enumerate(zip(r['k']['classic'],r['k']['hifi'],pk,pa,strict=True)):
        c,h=np.array(c),np.array(h)
        t=np.deg2rad(param[0]);expected=param[1]*np.array([np.sin(t),np.cos(t)])/scale*(1 if peak[0]>=peak[1] else -1)
        np.testing.assert_allclose(expected,h,atol=1e-9)
        delta=scale*c-prior[i]
        assert abs(delta).max()<4.000001 and np.max(abs(delta*5-np.rint(delta*5)))<1e-5
        theta=lambda v:np.degrees(np.arctan2(*v))%180
        dif=lambda u,v:abs((theta(u)-theta(v)+90)%180-90)
        result.append(dict(d=i,classic=c,hifi=h,classic_deg=theta(c),hifi_deg=theta(h),axial=dif(c,h),yx_swap_diagnostic=dif(c,h[::-1]),
            signed_delta=h-c,vector_distance=np.linalg.norm(h-c),ratio=max(peak)/min(peak),weak=max(peak)<1.1*min(peak),
            boundary=np.isclose(abs(delta),4).any(),offset_bins=delta,outside_even_flipped=min(abs(scale*h*s-prior[i]).max() for s in [1,-1])>4.000001,
            triad=r['k'].get('triad',[None]*3)[i]))
    return result
def sources():
    allrows=rows('c46_49_pilot/real')
    out={};axes={};scores={}
    for split in ['C20','BioSR_MT','CCPs','Lysosomes','C53']:
        bs=split=='C53'
        rr=rows('c53_bsim/fields') if bs else [r for r in allrows if r['split']==split]
        aa=axes[split]={r['key' if bs else 'file']:axis(r,bs) for r in rr}
        flat=sum(aa.values(),[])
        angles=np.array([z['axial'] for z in flat])
        rec=out[split]=dict(n=len(flat),median=np.median(angles),above2=sum(angles>2),above30=sum(angles>30),
          swap_median=np.median([z['yx_swap_diagnostic'] for z in flat]),by_axis=np.median(angles.reshape(-1,3),0),
          **{k:sum(z[k] for z in flat) for k in ['weak','boundary','outside_even_flipped']})
        if bs:
            for ref in ['wiener','fista']:
                y=np.array([[[[z[ref][0] for z in r['scores'][k][m]] for m in ['Two','Aniso']] for k in ['classic','hifi','adapted']] for r in rr]).mean((0,3))
                rec[ref]=[y,np.diff(y[1]-y[0])[0]]
            rec['coverage']=np.mean([r['coverage'] for r in rows('c53_bsim/support')],0)
            continue
        names=list(aa)
        if split=='C20':
            assert set(names)=={f'Microtubules_Cell_{i:03}_level_02.tif' for i in set(range(1,56))-set(range(1,56,6))-{54}}
        order=['classic','hifi','triad']
        x=np.array([[[r['scores'][k][m] for m in ['Two','Aniso']] for k in order] for r in rr])[:,:,:,:,0]
        v=x.mean(3);g=v[:,:,1]-v[:,:,0];i=g[:,1]-g[:,0]
        pos=(g[:,0]>0)&(g[:,1]<0);neg=(g[:,0]<0)&(g[:,1]>0)
        choice=[max(order,key=lambda k:np.mean(r['projection'][k])) for r in rr]
        assert choice==[r['choice'] for r in rr]
        rec.update(means=v.mean(0),G=g.mean(0),I=stat(i),both=sum(np.all(v[:,1]>v[:,0],1)),pn=sum(pos),np=sum(neg),
          tied=sum((g[:,:2]==0).any(1)),same=sum(g[:,0]*g[:,1]>0),choice=dict(Counter(choice)),
          chosen=np.mean([u[order.index(k)] for u,k in zip(v,choice)],0))
        scores[split]={n:dict(means=u,I=w,choice=k) for n,u,w,k in zip(names,v,i,choice)}
        if split=='C20':
            median=np.median(i[pos]);ix=min(np.flatnonzero(pos),key=lambda j:abs(i[j]-median))
            rec['representative']=[names[ix],median,i[ix],x[ix,:,:,0],[(names[h],i[h]) for h in np.flatnonzero(pos) if np.isclose(abs(i[h]-median),abs(i[ix]-median))]]
            for key in ['boundary','weak']:
                mask=np.array([any(z[key] for z in a) for a in aa.values()])
                rec[key+'_fields']=[(int(sum(u)),float(i[u].mean()) if u.any() else None) for u in (mask,~mask)]
    save('directions',axes);save('source_fields',scores);save('sources',out)
    return list(axes['C20'])
def phase(names):
    records=[j('c41/fields/'+n+'.json') for n in names]
    for n,r in zip(names,records):assert r['source']==sha(A/'c36/hifi_transfer'/(n+'.json'))
    x=np.array([[r['scores'][k] for k in ('original','reverse','compensate')] for r in records])[:,:,:,0]
    g=x.mean(2);loss=g[:,0]-g[:,1];ix=np.argmin(abs(loss-np.median(loss)))
    save('phase',dict(fields=dict(zip(names,g)),means=g.mean(0),loss=stat(loss),median=np.median(loss),selected=names[ix],s42=x[ix,:,0],orig_minus_comp=stat(g[:,0]-g[:,2])))
def training():
    rr=rows('c52_cross/fields')
    assert len(rr)==34
    u=np.array([[r['scores'][k] for k in ('classic','triad','hifi')] for r in rr])[:,:,:,:,0].mean(3)
    g=u[:,:,1]-u[:,:,0];y=g[:,0]-g[:,1]
    save('training',dict(means=u.mean(0),gaps=[stat(z) for z in g.T],I=stat(y),native=stat(u[:,0,1]-u[:,1,0]),fields={r['file']:dict(gaps=v,I=z) for r,v,z in zip(rr,g,y)},
      structure={k:stat(y[[r['file'].startswith(k) for r in rr]]) for k in ['ER','CCPs','Microtubules','Factin']}))
def grating():
    arms=[[17,94,100],[122,123,124]]
    raw=[dict(db.execute("select sample_name,model_psnr from sim_metrics where eval_split='val' and run_id=? order by sample_name",(i,))) for i in sum(arms,[])]
    names=list(raw[0]);assert len(names)==16 and all(list(q)==names for q in raw)
    x=np.array([list(q.values()) for q in raw]).reshape(2,3,16)
    o={'means':x.mean((1,2)),'contrast':stat((x[0]-x[1]).mean(0))}
    for k,y in [('seed42',x[:,0]),('pooled',x.mean(1))]:
        o[k]=names[np.abs(y-y.mean(1,keepdims=True)).sum(0).argmin()]
    for m in [0,1]:
        ratios=np.array([[z['dc_ac_ratio'] for z in j(f'c33/grating_match{m}_blind1_rep{rep}.json')['rows']] for rep in range(3 if m else 1)])
        o['ratio'+str(m)]=dict(mean=ratios.mean(),max=ratios.max(),pair0=ratios[:,0])
    for group,ids in [('Full9',[136,152,153]),('FullStem',[139,156,157]),('Eq',[140,143,144])]:
        rounds=[]
        for rep in range(3):
            r=j(f'c33/grating_match1_blind1_rep{rep}.json')
            assert [z['pair'] for z in r['rows']]==list(range(24))
            for i in ids:
                assert r['models'][str(i)]['sha256']==assets[str(i)]['sha256']
                sc=[z['scores'][str(i)] for z in r['rows']]
                mar=np.array([z['margin'] for z in sc])
                rounds.append([i,rep,sum(z['hit'] for z in sc),sum(z['tie'] for z in sc),mar.mean(),sum(mar>0)])
        o[group]=dict(rounds=rounds,margin=np.mean([v[4] for v in rounds]))
    save('grating',o)
def noise():
    rr=rows('c39/fields/snr_very_low')
    assert len(rr)==16
    def ar(arm):
        return np.array([[[r['scores'][arm+'_s'+str(s)][k] for k in ['psnr','ssim','sr_frc']] for s in (42,123,2026)] for r in rr])
    x=ar('mw_no_hf_retrain');y=ar('single_w050_retrain')
    ext=[r for r in rows('c43/fields') if r['group']=='original']
    assert {r['name'] for r in ext}=={next(iter(r['scores'].values()))['file'] for r in rr}
    v=np.array([r['scores'] for r in ext])
    save('noise',dict(means=[x.mean((0,1)),y.mean((0,1))],effects=[stat(z,3) for z in (x-y).mean(1).T],
       fields={next(iter(r['scores'].values()))['file']:d for r,d in zip(rr,x-y)},C43_other_draws=(v[:,:,0]-v[:,:,1]).mean((0,1,2))))
def slides():
    p=next((P/'report').glob('*final_v2.pptx'))
    z=zipfile.ZipFile(p);pdf=fitz.open(p.with_suffix('.pdf'))
    imgs={}
    for f in list((A.parent/'presentation_figures').glob('*.png'))+list((A.parent/'r221_experiment_figures').glob('*.png')):
        with Image.open(f) as im:imgs[sha(f)]=[f.name,im.size,im.info.get('dpi')]
    o={}
    for i,page in enumerate(pdf,1):
        def get(folder,stem):
            return ''.join(t.text or '' for t in ET.fromstring(z.read(f'ppt/{folder}/{stem}{i}.xml')).iter() if t.tag.endswith('}t'))
        body=get('slides','slide');notes=get('notesSlides','notesSlide');text=page.get_text()
        norm=lambda t:re.sub(r'\s','',t).replace('−','-')
        nums=lambda t:re.findall(r'\d+\.\d+',t)
        paths=[posixpath.normpath('ppt/slides/'+r.get('Target')) for r in ET.fromstring(z.read(f'ppt/slides/_rels/slide{i}.xml.rels')) if r.get('Type').endswith('image')]
        mapped={q:imgs.get(hashlib.sha256(z.read(q)).hexdigest()) for q in paths}
        o[i]=dict(counts=[len(t) for t in [body,notes,text]],decimals=[nums(t) for t in [body,notes,text]],body_pdf_missing=list((Counter(norm(body))-Counter(norm(text))).elements())[:40],images=mapped)
    save('slides',o)
def stats():
    o={}
    for tag in ['full','no_s42']:
        rr=list(csv.DictReader((A/'r221_R/families_full_and_no_s42.csv').open()))
        for typ in ['all122','unique117']:
            k=tag+'_holm_'+typ
            vals=[]
            for r in rr:
                if not r[k]:continue
                n=int(r['n_fields'])-int(r[tag+'_zeros']);w=int(r[tag+'_wins'])
                vals.append((min(1,2*sum(math.comb(n,i) for i in range(min(w,n-w)+1))/2**n),float(r[k])))
            a,b=np.array(sorted(vals)).T
            adj=np.minimum(1,np.maximum.accumulate(a*np.arange(len(a),0,-1)))
            o[tag+typ]=[len(a),sum(adj<.05),max(abs(adj-b))]
    o['refs']={str(k):v.split('C56=')[1].split(']')[0]+']' for k,v in db.execute("select run_id,loss_config from sim_runs where loss_config like '%C56=%'")}
    o['metrics']=db.execute("select run_id,eval_split,count(*),count(squirrel_rse),count(model_fwhm_px) from sim_metrics group by run_id,eval_split").fetchall()
    save('checks',o)
if __name__=='__main__':
    phase(sources());training();grating();noise();slides();stats()
    print('all checks complete')
