from pathlib import Path
import numpy as np, json, csv, sys
from scipy.signal import find_peaks
from scipy.stats import binomtest
ar=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records'
o=ar/'v2_2_master'
def read(p):return json.loads(p.read_text('utf8'))
cfg=read(o/'protocol.json')
def emit(name,rows):
    with (o/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def dump(name,d):
    (o/(name+'.json')).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda a:a.tolist()),'utf8')
def records(tag):
    rec={}
    for p in sorted((o/tag).glob('*.json')):
        a=read(p)
        k=a['field'],a['source'],a['model'],a['seed']
        assert k not in rec and a['run']==cfg['runs'][k[2]][cfg['seeds'].index(k[3])]
        rec[k]=a
    return rec
def measure(profile):
    x=np.maximum(profile-np.percentile(profile,10),0)
    for i,c in enumerate(read(o/'p2_protocol.json')['centers']):
        a=x[c-16:c+17]
        pk=find_peaks(a,prominence=max(.03*a.max(),1e-6),distance=2)[0]
        d=0.
        px=nm=None
        if len(pk)>=2:
            l,r=sorted(pk[np.argsort(a[pk])[-2:]])
            m=(a[l]+a[r])/2
            v=min(a[l:r+1])
            d=(m-v)/(m+v+1e-12)
            px=r-l
            def shift(j):
                u,b,w=a[j-1:j+2]
                if u+w>=2*b:return np.nan
                return .5*(u-w)/(u-2*b+w)
            left,right=shift(l),shift(r)
            if abs(left)<=.5 and abs(right)<=.5:nm=32.5*(px+right-left)
        yield dict(index=i,center=c,n=len(pk),D=d,px=px,nm=nm)
def audit2(rows):
    from scipy.ndimage import gaussian_filter,rotate
    from v21b_argosim_fetch_check import decode_zarr_array
    base=ar/'v2_1_phase2_builder_b/argosim'
    folder=ar.parents[3]/'datasets/Task4/external_v21b/argosim'/read(base/'metadata.json')['first_group_root']
    raw,off,gain=[decode_zarr_array(folder/k) for k in ('imgs_raw','offset','gain')]
    x=(raw.reshape(9,950,950)-off)/gain
    wf=np.maximum(x,0).astype('f').mean(0)
    line=rotate(wf,read(o/'p2_protocol.json')['angle'],reshape=False)[415:535].mean(0)
    y=gaussian_filter(line,4)
    peaks=find_peaks(y,height=.2*y.max(),distance=19)[0]
    print('WF',peaks)
    dump('full_wf_check',dict(centers=peaks,crop_negative=(x[:,224:726,224:726]<0).mean(),line=line))
    tab=[]
    for s in ('classic','local','author'):
        for mode in ('primary','all'):
            for avg in (True,False):
                subset=[r for r in rows if r['source']==s and r['index']>=6 and (r['seed']=='mean')==avg and (mode=='all' or r['variant']==mode)]
                two,ani=[[r for r in subset if r['model']==m] for m in ('Two','Aniso')]
                assert [(r['seed'],r['variant'],r['index']) for r in two]==[(r['seed'],r['variant'],r['index']) for r in ani]
                a,b=[np.array([[r['nm'],r['D']] for r in rr],float) for rr in (two,ani)]
                z=b-a
                tab.append(dict(source=s,variants=mode,aggregation='mean_profile' if avg else 'seeds',total=len(z),valid=np.isfinite(z[:,0]).sum(),nm_min=np.nanmin(z[:,0]),nm_max=np.nanmax(z[:,0]),D_min=z[:,1].min(),D_max=z[:,1].max(),inc_Two=(np.diff(a[:,0].reshape(-1,4))>0).all(1).sum(),inc_Aniso=(np.diff(b[:,0].reshape(-1,4))>0).all(1).sum()))
    emit('matched',tab)
def p2():
    rec=records('p2')
    assert len(rec)==18
    wf=read(o/'wf.json')
    old=list(csv.DictReader((ar/'v2_1_phase2_builder_b/argosim_eval/profiles.csv').open(encoding='utf-8-sig')))
    rows=[];checks=[];counts=[]
    def add(s,m,t,v,x):
        a=list(measure(np.asarray(x)))
        rows.extend(dict(source=s,model=m,seed=t,variant=v,**i) for i in a)
        d=np.array([i['D'] for i in a])
        counts.append(dict(source=s,model=m,seed=t,variant=v,mean=d.mean(),**{'D'+str(q):int((d>=q/100).sum()) for q in (5,10,15,20,25)}))
        return d
    for v,x in wf.items():
        add('wf','wf',0,v,x)
        for s in ['classic','local','author']:
            for m in cfg['runs']:
                stack=[]
                for t in cfg['seeds']:
                    r=rec['argo',s,m,t]
                    stack.append(r['profiles'][v])
                    d=add(s,m,t,v,stack[-1])
                    if v=='primary':
                        a,=[z for z in old if int(z['run_id'])==r['run'] and z['source']==s]
                        dw=r['wf_rse']-float(a['wf_rse_sigma2'])
                        dd=np.round(d,4).mean()-float(a['mean_dip_contrast'])
                        bad=any((d>=q/100).sum()!=int(a[f'resolved_dip{q}_count']) for q in (10,20))
                        checks.append(dict(source=s,run=r['run'],wf_delta=dw,D_delta=dd,alarm=int(bad or abs(dw)>1e-4 or abs(dd)>.00011)))
                add(s,m,'mean',v,np.mean(stack,0))
    emit('ladder',rows);emit('counts',counts);emit('argo_check',checks)
    audit2(rows)
    print('alarms',sum(z['alarm'] for z in checks))
    for z in counts:
        if z['seed']=='mean':
            print(z['variant'],z['source'],z['model'],*[round(r['nm'] or 0,2) for r in rows if r['seed']=='mean' and r['index']>=6 and all(z[k]==r[k] for k in ('variant','source','model'))])

def desc(x):
    x=np.asarray(x)
    assert np.isfinite(x).all()
    p=int((x>0).sum());n=int((x<0).sum())
    loo=(x.sum()-x)/(len(x)-1)
    b=np.random.default_rng(42).choice(x,(10000,len(x))).mean(1)
    return dict(mean=x.mean(),ci=np.percentile(b,[2.5,97.5]),counts=[p,n,len(x)-p-n],sign=binomtest(p,p+n).pvalue if p+n else 1,loo=[loo.min(),loo.max()])
def p1():
    rec=records('p1')
    g=read(o/'geometry.json')
    assert len(rec)==528 and len(g)==44
    audit=[];geom=[];rows=[];summary={}
    for f,h in g.items():
        old=read(ar/'c36/hifi_transfer'/(f+'.json'))
        for m in cfg['runs']:
            for i,t in enumerate(cfg['seeds']):
                r=rec[f,'H0',m,t]
                delta=np.array(r['scores']['clipped'])-old[m.lower()][i]
                audit.append(dict(field=f,run=r['run'],d15=delta[0],d22=delta[1]))
                for tag in ('H0','H1'):
                    z=rec[f,tag,m,t]
                    k=np.array([u[0] for u in z['k_phase_coh']])
                    assert abs(k-h[tag]['k']).max()<1e-10
                    assert np.min(list(z['norms'].values()))>0
        for j in range(3):
            u,v=[np.array(h[tag]['k'][j]) for tag in ('H0','H1')]
            geom.append(dict(field=f,axis=j,shift=h['shift'][j],opp=int(u@v<0),angle=np.degrees(np.arctan2(abs(u[0]*v[1]-u[1]*v[0]),abs(u@v))),**{tag:h[tag]['sign_ratio'][j] for tag in ('H0','H1')}))
    emit('axes',geom);emit('replay',audit)
    for ref in ('clipped','signed'):
        for i,band in enumerate(('15','22')):
            def scores(m,h):
                return np.array([[rec[f,h,m,t]['scores'][ref][i] for t in cfg['seeds']] for f in g])
            a,b,c,d=[scores(m,h) for h in ('H0','H1') for m in ('Two','Aniso')]
            diff=(d-c)-(b-a)
            vals=dict(Two0=a,Aniso0=b,Two1=c,Aniso1=d,TwoGain=c-a,AnisoGain=d-b,G0=b-a,G1=d-c,I=diff)
            means={k:x.mean(1) for k,x in vals.items()}
            for j,f in enumerate(g):
                rows.append(dict(field=f,ref=ref,band=band,**{k:x[j] for k,x in means.items()}))
            s={k:desc(x) for k,x in means.items()}
            x,y=means['G0'],means['G1']
            s.update(seed=diff.mean(0),omit42=desc(diff[:,1:].mean(1)),pn=((x>0)&(y<0)).sum(),np=((x<0)&(y>0)).sum(),both=((c.mean(1)>a.mean(1))&(d.mean(1)>b.mean(1))).sum())
            for lock in (True,False):
                mask=np.array([h['H0']['gap_error']<=5 for h in g.values()])==lock
                if mask.sum()>1:s['H0gap5_'+str(lock)]={k:[mask.sum(),means[k][mask].mean()] for k in ('TwoGain','AnisoGain','G0','G1','I')}
            labels=[''.join('Y' if h[t]['gap_error']<=5 else 'N' for t in ('H0','H1')) for h in g.values()]
            s['exploratory']={}
            for label in sorted(set(labels)):
                mask=np.array(labels)==label
                s['exploratory'][label]=dict(n=int(mask.sum()),**{k:v[mask].mean() for k,v in means.items()})
            summary[ref+band]=s
            print(ref,band,*(round(v.mean(),7) for v in means.values()),s['I'],s['pn'],s['np'],s['both'])
    dump('paired',summary);emit('fields',rows)
    for k in ['d15','d22']:
        z=np.abs([v[k] for v in audit])
        print(k,z.max(),(z>1e-4).sum())
if __name__=='__main__':{'p1':p1,'p2':p2}[sys.argv[1]]()
