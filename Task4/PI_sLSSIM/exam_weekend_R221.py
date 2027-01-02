"""Independent R221 field review. Read only by default, --archive creates one new JSON."""
from pathlib import Path
import json,sqlite3,hashlib,collections,os,sys
PROJECT_ROOT=Path(__file__).resolve().parents[2]


def run_review():
    os.chdir(PROJECT_ROOT)
    A=Path('output/Task4/PI_sLSSIM/archive_records'); P=A/'plan_c_R221'; T=Path('Task4/PI_sLSSIM')
    j=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    db=sqlite3.connect('file:db/sim_experiments.db?mode=ro',uri=True)
    q=lambda s:db.execute(s).fetchall()
    B=A/'c44_oe_bridge'; F=A/'c46_49_pilot'; C=A/'c50_classic_aniso'; X=A/'c52_cross'; D=A/'c53_bsim'; H=A/'c54_response'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    data=Path("datasets/Task4")
    groups=dict(Full9=[136,152,153],Two=[138,141,142],Full_MW=[199,200,211],MW_no_hf=[167,192,196],Aniso=[173,195,197],C50=[219,221,220])
    files=lambda d:sorted(d.glob('*.json'))
    import numpy as np
    from scipy.stats import binomtest,spearmanr
    np.set_printoptions(precision=6,suppress=True)
    def stat(y):
        y=np.asarray(y)
        x=y.mean(axis=1) if y.ndim==2 else y
        n=len(x)
        z=np.random.default_rng(42).choice(x,(10000,n)).mean(1)
        l=(x.sum()-x)/(n-1)
        w=int(sum(x>0)); m=int(sum(x!=0))
        return dict(mean=x.mean(),ci=np.quantile(z,[.025,.975]).tolist(),loo=[l.min(),l.max()],wins=w,n=n,zeros=n-m,sign_p=binomtest(w,m).pvalue if m else 1.,seeds=y.mean(0).tolist())
    def holm(f,key='holm'):
        mx=0
        for i,v in enumerate(sorted(f,key=lambda r:r["sign_p"])):
            mx=max(mx,min(1,(len(f)-i)*v["sign_p"]))
            v[key]=mx
    def show(y):
        r=stat(y)
        return np.round([r['mean'],*r['ci'],*r['loo'],r['wins'],r['sign_p'],*np.atleast_1d(r['seeds'])],6)
    core={};struct={};early={};pressure={};post={}
    splits=['val','snr_low','snr_very_low','mie_scattering','zernike_aberration']
    fields=sorted(p.name for p in (data/'val/raw').glob('*.tif'))
    M={}
    # Build the native matrix from individual records, before reading any summaries.
    for s in splits:
        folder=data/('val' if s=='val' else 'val_stress/'+s)
        rows=[]
        assert len(files(P/s))==16
        for n in fields:
            r=j(P/s/(n+'.json'))
            assert r['runs']==groups and r['file']==n
            for k in ['raw','gt']:
                assert sha(folder/k/n)==r[k]
            assert r['gt']==j(P/'val'/(n+'.json'))['gt']
            a=r['scores']['original']
            if s in ['val','snr_very_low']:
                p=B/('val' if s=='val' else 'stress')/(n+'.json')
                assert sha(p)==r['reused'] and j(p)['scores']['original']=={k:v for k,v in a.items() if k!='C50'}
            rows.append(a)
        M[s]={k:np.array([r[k] for r in rows]) for k in groups}
        for k,v in M[s].items():
            assert v.shape==(16,3,6) and np.isfinite(v).all()
            print(s,k,v.mean((0,1)))
        for k,b in [('C50','Aniso'),('MW_no_hf','Two')]:
            for i,m in [(0,'PSNR'),(4,'HF22')]:
                pressure[s+'/'+k+'-'+b+'_'+m]=stat((M[s][k]-M[s][b])[:,:,i])
    L,V=M['snr_low'],M['snr_very_low']
    for k in groups:
        a=L[k]-L['Two']; b=V[k]-V['Two']; d=b-a
        print('shift',k,'own', (V[k]-L[k]).mean((0,1)), 'vs Two',d.mean((0,1)))
        if k=='Two':continue
        for sl in [slice(16),slice(8),slice(8,16)]:
            x=d[sl,:,0]
            print(k,'ends',a[sl,:,0].mean(),b[sl,:,0].mean(),'did',show(x),'pos seeds',(x>0).sum(0),'range',x.mean(1).min(),x.mean(1).max())
        if k in ['Full_MW','MW_no_hf','C50']:
            for i,m in [(0,'PSNR'),(4,'HF22')]:
                for tag,z in zip(['120','45','45-120'],[a,b,d]):
                    post[k+'-Two_'+m+'_'+tag]=stat(z[:,:,i])
            for i,z in enumerate(d.transpose(2,0,1)):print('endpoints',k,i,show(z))
    for m in [L,V]:
        for sl in [slice(8),slice(8,16)]:
            print('order',[(k,round(m[k][sl,:,0].mean(),4),round(m[k][sl,:,4].mean(),5)) for k in groups])
    # Pair by file and seed, keeping C36 and C44 replays distinct.
    cohorts={}
    for p in files(F/'real'):
        r=j(p); s=r['split'];cohorts.setdefault(s,[]).append(r)
        assert r['source']==sha(B/s/p.name)
        assert r['choice']==max(r['projection'],key=lambda t:np.mean(r['projection'][t]))
    for s,rows in cohorts.items():
        def scores(src,k):
            return np.array([r['scores'][r['choice'] if src=='choice' else src][k] for r in rows])
        for k in ['Two','Aniso','Full_MW','MW_no_hf']:
            c,h,t,o=[scores(l,k) for l in ['classic','hifi','triad','choice']]
            print('C47',s,k,np.array([c,h,t,o]).mean((1,2)).flatten())
            if k=='Two':continue
            a=c-scores('classic','Two'); b=h-scores('hifi','Two')
            for i in range(2):
                v=(b-a)[:,:,i]
                struct[s+'_'+k+'_'+str(i)]=stat(v)
                print('swap',s,k,i,a[:,:,i].mean(),b[:,:,i].mean(),show(v))
                if s=='C20' and k=='Aniso':
                    if not i:core['C45']=stat(v)
                    strong=[not r['weak'] for r in rows]
                    alt=np.array([np.subtract(r['scores']['flip']['Aniso'],r['scores']['flip']['Two']) if r['weak'] else b[u] for u,r in enumerate(rows)])
                    print('strong',sum(strong),show(v[strong]),'flip',show((alt-a)[:,:,i]),'ends',show(a[:,:,i]),show(b[:,:,i]))
    rows=cohorts['C20']
    ext=[]
    for r in rows:
        seeds=[]
        for slot,base in enumerate([C,C/'s123',C/'s2026']):
            z=j(base/'external'/(r['file']+'.json'))
            assert z['file']==r['file']
            for src in ['classic','hifi']:assert np.max(abs(np.subtract(z[src][0],r['scores'][src]['Aniso'][slot])))<6e-6
            seeds.append([z[t] for t in ['classic','hifi']])
        ext.append(seeds)
    E=np.array(ext)
    print('C50 absolute',E.mean((0,1)),'source',np.diff(E,axis=2).mean((0,1)))
    for i in range(2):
        g=E[:,:,:,1,i]-E[:,:,:,0,i]
        v=g[:,:,1]-g[:,:,0];core['C50_'+str(i)]=stat(v)
        print('C50',i,show(g[:,:,0]),show(g[:,:,1]),show(v),'strong',show(v[[not r['weak'] for r in rows]]))
    internal=[j(p) for p in files(X/'fields')]
    I={l:np.array([r['scores'][l] for r in internal]) for l in ['classic','triad','hifi']}
    for l,x in I.items():
        print('C52',l,x.mean((0,2)),show((x[:,1]-x[:,0])[:,:,0]))
    g=I['classic']-I['triad']
    print('C52 source',g.mean((0,2)))
    vv=g[:,1]-g[:,0]; nn=I['classic'][:,1]-I['triad'][:,0]
    core['C52']=stat(vv[:,:,0]); core['native']=stat(nn[:,:,0])
    for i in range(4):print('C52 did/native',i,show(vv[:,:,i]),show(nn[:,:,i]))
    for k in sorted({r['file'].split('_Cell')[0] for r in internal}):
        ix=[r['file'].startswith(k) for r in internal]
        print('C52 by structure',k,show(vv[ix,:,0]),show(nn[ix,:,0]))
    idx=[t for t,r in enumerate(internal) if r['file'] in fields]
    assert [internal[t]['file'] for t in idx]==fields
    for l,i,k in [('classic',1,'C50'),('triad',0,'Aniso')]:
        print('replay delta',k,np.abs(I[l][idx,i]-M['val'][k][:,:,[0,1,3,4]]).max((0,1)))
    # Reconstruct the early comparisons from SQLite, never from the author summary.
    old=dict(L1=[17,94,100],block=[92,96,102],shuffle=[93,97,103],pixel=[84,95,101],P2=[26,114,119],P5=[29,112,117],P7=[31,113,118],Hess=[20,115,120],Sparse=[21,116,121])
    for s in splits:
        raw={(i,n):z for i,n,*z in q("select run_id,sample_name,model_psnr,model_ssim,model_fwhm_px,gt_fwhm_px,squirrel_rse from sim_metrics where eval_split='"+s+"'")}
        G={k:np.array([[raw[i,n] for i in ids] for n in fields]) for k,ids in old.items()}
        for k,b in [(k,'L1') for k in old if k!='L1']+[('P7','P5'),('P5','P2'),('block','shuffle')]:
            early[s+'/'+k+'-'+b]=stat((G[k]-G[b])[:,:,0])
        if s=='val':
            for k,ids in old.items():
                z=j(P/'bands'/(k+'.json'));assert z['files']==fields
                a=np.array([z['scores'][str(i)] for i in ids]).transpose(1,0,2)
                print('bands',k,a.mean((0,1)),abs(G[k][:,:,0]-a[:,:,0]).max(),abs(G[k][:,:,2]-G[k][:,:,3]).mean())
    families=dict(core=core,structural=struct,early=early,pressure=pressure,posthoc=post)
    allrows=[v for f in families.values() for v in f.values()]
    holm(allrows,'all122')
    ref=j(P/'influence.json');mat=j(P/'matrix.json');hist=j(P/'early.json')
    print('matrix max',max(abs(v.mean((0,1))-mat['splits'][s]['means'][mat['groups'].index(k)]).max() for s,m in M.items() for k,v in m.items()))
    deviations={}
    for name,f in families.items():
        holm(list(f.values()))
        deltas=[]
        for k,v in f.items():
            if name in ref:e=ref[name][k]
            elif name=='posthoc':e=mat['posthoc_noise'][k]
            else:
                s,t=k.split('/')
                e=hist['scenarios'][s]['contrasts'][t]['psnr'] if name=='early' else mat['splits'][s]['contrasts'][t]
            deltas.append([np.max(abs(np.array(v[a])-e[a])) for a in ['mean','ci','loo','wins','n','sign_p','holm']])
        deviations[name]=np.max(deltas,0)
        print(name,len(f),'max delta',np.max(deltas,0),'zeros',sum(v['zeros'] for v in f.values()))
        for k,v in f.items():
            if v['holm']<.05:print(k,round(v['mean'],7),v['holm'],v['all122'])
    import tifffile
    from scipy.stats import rankdata
    def ranks(x):
     return np.r_[rankdata(x[:8]),rankdata(x[8:])]
    def rho(x,y):
     return np.array([spearmanr(x,y).statistic,np.corrcoef(ranks(x),ranks(y))[0,1],len(set(x.argsort()[-4:])&set(y.argsort()[-4:]))])
    pr=[];variances=[]
    for n in fields:
     x=tifffile.imread(data/'val/raw'/n).astype(float).reshape(3,3,-1);dc=x.mean(1,keepdims=True)
     pr.append([-x.mean(),-np.sqrt(((x-dc)**2).mean()/(dc**2).mean())])
     variances.append(tifffile.imread(data/'val/gt'/n).astype(float).var()/65535**2)
    risk=np.ptp(np.array([v[idx,:,:,0].mean(2) for v in I.values()]),0)
    alerts={}
    for run in [8,9,10,11,14,15]:
     z=np.array(q(f"select fg_aleau,fg_episu,model_nrmse,-model_psnr from sim_metrics where run_id={run} and eval_split='val' order by sample_name"))
     for a in ([*z.T[:2],*np.array(pr).T] if run==8 else z.T[:2]):
        alerts.setdefault(run,[]).append(np.array([rho(a,v) for v in [*z.T[2:],*risk.T]]))
        print('alert',run,np.array([rho(a,v) for v in [*z.T[2:],*risk.T]]).flatten())
    def affine(x):
     return -10*np.log10(1-x[:,:,2]**2)
    def penalty(x):
     return -10*np.log10(np.array(variances)[:,None])+affine(x)-x[:,:,0]
    for k in groups:
     a=affine(L[k])-affine(L['Two']); b=affine(V[k])-affine(V['Two'])
     print('aff',k,a.mean(),b.mean(),show(b-a), 'penalty',penalty(L[k]).mean(),penalty(V[k]).mean(),penalty(L[k]).min())
     print('own',k,show((V[k]-L[k])[:,:,0]))
    def gap(k,i):return (V[k]-L[k])[:,:,i]
    for a,b in [('C50','Aniso'),('Full_MW','MW_no_hf')]:print('interaction',a,b,show(gap(a,0)-gap(b,0)))
    for k in groups:
     print('SSIM',k,show(gap(k,1)-gap('Two',1)))
    z=[v for i,v in enumerate(allrows) if i!=list(families['structural']).index('C20_Aniso_0')+5 and not (i>=104 and list(post)[i-104] in ['MW_no_hf-Two_PSNR_120','MW_no_hf-Two_PSNR_45','MW_no_hf-Two_HF22_120','MW_no_hf-Two_HF22_45'])]
    holm(z,'unique');print('unique',len(z),sum(v['unique']<.05 for v in z),[v['unique'] for v in core.values()],struct['CCPs_Aniso_0']['unique'],early['val/block-shuffle']['unique'])
    v=I['hifi']-I['classic']
    for i in range(4):print('H-C',i,show(v[:,1,:,i]-v[:,0,:,i]))
    for k in ['C20','CCPs','BioSR_MT','Lysosomes']:
     rows=cohorts[k];print('choices',k,collections.Counter(r['choice'] for r in rows))
     a=np.array([[np.subtract(r['scores'][src]['Aniso'],r['scores'][src]['Two']) for src in ['classic','hifi']] for r in rows]).mean(2)
     print('flips',((a[:,0]>0)&(a[:,1]<0)).sum(0),((a[:,0]<0)&(a[:,1]>0)).sum(0))
     ang=np.array([[np.rad2deg(np.arctan2(*np.array(r['k'][src]).T)) for src in ['classic','hifi']] for r in rows])
     y=abs((ang[:,0]-ang[:,1]+90)%180-90)
     print('angle quantiles',np.quantile(y,[0,.25,.5,.75,1]),(y>30).sum(),np.mean(y,0))
     if k=='C20':
      from itertools import permutations
      alt=np.array([abs((ang[:,0]-ang[:,1][:,list(p)]+90)%180-90).mean(1) for p in permutations(range(3))])
      print('perm',np.min(alt,0).mean(),collections.Counter(alt.argmin(0)))
      for source in ['classic','hifi','triad']:
       h=np.array([r['k'][source] for r in rows]);print(source,h[0])
      print('ext C50-Two',show(E[:,:,0,1,0]-np.array([r['scores']['classic']['Two'] for r in rows])[:,:,0]), show(E[:,:,1,1,0]-np.array([r['scores']['hifi']['Two'] for r in rows])[:,:,0]))
    for coords in [slice(8),slice(8,16)]:
     for k in groups:
      a=L[k][coords,:,0]-L['Two'][coords,:,0];b=V[k][coords,:,0]-V['Two'][coords,:,0];print('threshold',k,(a.mean(1)>0).sum(),(b.mean(1)>0).sum())
    for k in ['Full_MW','MW_no_hf','C50']:
     s=gap(k,0)-gap('Two',0)
     print('struct',k, np.quantile(np.random.default_rng(42).choice(s[:8].mean(1),(10000,8)).mean(1)-np.random.default_rng(43).choice(s[8:].mean(1),(10000,8)).mean(1),[.025,.975]))
     print('affstrata',k,[(affine(w[k])-affine(w['Two'])).reshape(2,8,3).mean((1,2)) for w in (L,V)])
     print('seed means',k,[(w[k]-w['Two'])[:,:,0].mean(0) for w in (L,V)])
    # Check the complete archive, not just rounded means.
    assert all(np.max(v)<1e-10 for v in deviations.values())
    # Export only the independent audit. Re-running without --archive is read-only.
    summary={'families':families,'order':fields,'source_order':['classic','hifi'],'runs':groups,
             'additional':{},'matrix':{},'BioSR_HiFi_minus_classic':{},'C20_estimator_angles_deg':{}}
    for s,methods in M.items():
        summary['matrix'][s]={k:dict(overall=v.mean((0,1)),ccps=v[:8].mean((0,1)),mt=v[8:].mean((0,1)),by_seed=v.mean(0)) for k,v in methods.items()}
    for k in groups:
        if k=='Two':continue
        d=gap(k,0)-gap('Two',0)
        aff=affine(V[k])-affine(V['Two'])-affine(L[k])+affine(L['Two'])
        summary['additional'][k]=dict(each=d,all=stat(d),ccps=stat(d[:8]),mt=stat(d[8:]),
                                    affine=stat(aff),metric_changes=[stat(gap(k,i)-gap('Two',i)) for i in range(6)])
    for r in cohorts['C20']:
        t,u=[np.rad2deg(np.arctan2(*np.array(r['k'][s]).T)) for s in ['classic','hifi']]
        summary['C20_estimator_angles_deg'][r['file']]=abs((t-u+90)%180-90)
    h=I['hifi']-I['classic']
    for i,key in enumerate(['PSNR','SSIM','HF15','HF22']):
        summary['BioSR_HiFi_minus_classic'][key]=stat(h[:,1,:,i]-h[:,0,:,i])
    summary['C50_Aniso_noise_interaction']=stat(gap('C50',0)-gap('Aniso',0))
    summary['C20_means_Aniso_C50']=E.mean((0,1))
    summary['C52_means_Aniso_C50']={k:v.mean((0,2)) for k,v in I.items()}
    summary['C47']={s:{src:{k:np.mean([r['scores'][src][k] for r in rr],(0,1)) for k in ['Two','Aniso','Full_MW','MW_no_hf']} for src in ['classic','triad','hifi']} for s,rr in cohorts.items()}
    summary['C62']=alerts
    summary['archive_difference']=deviations
    summary['provenance']={str(f):sha(f) for f in [P/'manifest.json',A/'weekend_review_R221/manifest.json',Path('db/sim_experiments.db'),Path(__file__).resolve().relative_to(PROJECT_ROOT)]}
    text=json.dumps(summary,default=lambda x:x.tolist(),indent=2,allow_nan=False)
    dest=A/'exam_weekend_R221'/'statistics.json'
    if '--archive' in sys.argv:
        dest.parent.mkdir(exist_ok=True)
        with dest.open('x',encoding='utf8') as fp:
            fp.write(text+'\n')
    elif dest.exists():
        assert j(dest)==json.loads(text), 'Audit differs from saved result'
        print('Archive replay OK')
    if '--controls' in sys.argv:
        import zipfile, csv, io
        # Verify the redistributable candidate tables against local inputs.
        np.set_printoptions(precision=6,suppress=True)
        for p in Path('report').glob('C4*.zip'):
         z=zipfile.ZipFile(p)
         for line in z.read('SHA256SUMS').decode().splitlines():
          h,n=line.split();assert hashlib.sha256(z.read(n)).hexdigest()==h
         if 'fields.csv' in z.namelist():
          rows=list(csv.DictReader(io.StringIO(z.read('fields.csv').decode())))
          print(p.name,len(rows),len({(r['cell'],r['seed']) for r in rows}),rows[0].keys())
          for r in rows:
           f=j(F/'real'/('Microtubules_Cell_'+r['cell']+'_level_02.tif.json'))
           for s in ['classic','hifi']:
            for k in ['Two','Aniso']:
             ix=[42,123,2026].index(int(r['seed']))
             assert groups[k][ix]==int(r['run_'+k])
             assert max(abs(np.subtract([float(r[s+'_'+k+'_'+b]) for b in ['HF15','HF22']],f['scores'][s][k][ix])))<1e-5
        # C39/43 and the C44 frozen controls
        for s in ['val','snr_low','snr_very_low']:
         rows=[j(p) for p in files(A/'c39/fields'/s)]
         def ar(k):
          return np.array([[[r['scores'][k+'_s'+str(i)][m] for m in ['psnr','ssim','sr_frc']] for i in [42,123,2026]] for r in rows])
         w=ar('mw_no_hf_retrain')
         for k in ['single_w005_retrain','single_w018_retrain','single_w050_retrain']:
          v=w-ar(k)
          print('C39',s,k,v.mean((0,1)),v[:,1:].mean((0,1)),v[:,:,0].mean(0))
        for scope in ['original','extra']:
         v=np.array([j(p)['scores'] for p in files(A/'c43/fields') if j(p)['group']==scope])
         d=v[:,:,0]-v[:,:,1];print('C43',scope,len(d),d.mean((0,1,2)),d[:,:,1:,0].mean())
        rr=[j(p) for p in files(B/'probe_stress')]
        for label in rr[0]['scores']:print('C44 scale',label,np.array([r['scores'][label] for r in rr]).mean((0,2)))
        for ph in ['300','900']:
         rr=[j(p)['rows'][ph] for p in files(B/'probe_weights')]
         w=np.array([[[z[k]['share'] for k in ['target','given']] for z in r['pairs']] for r in rr]).mean(1)
         print('weights',ph,w.mean(0),sum(w[:,0]>w[:,1]),{k:round(np.mean([v['cosine'] for r in rr for v in r['scores'][k]]),6) for k in rr[0]['scores']})
        rr=j(A/'c34/core_fields.json')['rows']
        print('C20 dev',sum(r['sorted44'] and not r['c20'] for r in rr))
        for k in ['black','wf','two_stage','r140_e1g1','r140_e0g0']:
         print('C34',k,np.mean([[r['scores'][k][m] for m in ['old_psnr','psnr','pearson','band'][:2 if k=='black' else 4]] for r in rr if r['c20']],0))
        for mode in ['phase_steps','conventions']:
         rr=j(A/('c37/'+mode+'.json'))['rows'];print(mode,len(rr),{k:np.mean([r['cosine'] for r in rr if r['mode']==k]) for k in set(r['mode'] for r in rr)})
        for s in ['c41','c42/mw','c42/two']:
         rr=[j(p)['scores'] for p in sorted((A/s/'fields').glob('Micro*02.tif.json'))]
         print('C41/42',s,len(rr),{k:np.mean([r[k] for r in rr],(0,1)) for k in rr[0]})
        rr=[j(p)['scores'] for p in files(B/'C20')]
        for k in rr[0]['original']:
         print('DC',k,np.mean([np.subtract(z['original'][k],z['dc'][k]) for z in rr],(0,1)))
        for s in ['same_orient_phase_shift','off_axis_angle']:
         rr=[j(p) for p in files(P/s)]
         for p in files(P/s):
          r=j(p);o=B/s/p.name
          assert sha(o)==r['source'] and all(j(o)['scores'][m][k]==r['scores'][m][k] for m in r['scores'] for k in groups if k!='C50')
         print('suite',s,max(r['dc'] for r in rr))
         for k in groups:
          print(k,[round(np.mean([v['cosine'] for r in rr for v in r['scores'][m][k]]),6) for m in ['original','reverse','dc']])
        for ph in ['900_8','900_4','300_8','300_4']:
         rr=[j(p) for p in sorted((H/'fields').glob('*_'+ph+'.json'))]
         assert len(rr)==18 and all(len(r['rows'])==25 for r in rr)
         print('C54',ph,max(r['leak'] for r in rr))
         if ph=='900_8':
          for p,r in zip(files(P/'response'),rr):
           a=j(p);assert a['source']==sha(H/'fields'/(p.stem+'_900_8.json'))
           for y,x in zip(a['rows'],r['rows'],strict=True):
            assert all(x['scores'][k]==y['scores'][k] for k in x['scores']) and x['kind']==y['kind'] and x['value']==y['value']
          rr=[j(p) for p in files(P/'response')]
         for k in rr[0]['rows'][0]['scores']:
          val=np.array([[[v['cosine'] for v in x['scores'][k]] for x in r['rows']] for r in rr]).mean(2)
          print(k,val.mean(0)[[0,7,8,15,16,23,24]],(val[:,0]>val[:,7:9].mean(1)).sum())
        # C46. Fit the four through-origin slopes on gratings only.
        sim=[]
        for p in files(F/'simulation'):
         r=j(p);arr=[]
         for ph in [300,900]:
          g={a['tag']:a for a in r['rows'] if a['photons']==ph}
          def score(z):return np.mean([a['cosine'] for a in z['seeds']])
          for t,a in g.items():
           if t.startswith(('angle','radial')):
            arr.append([score(g['base'])-score(a),a['dk'],1-a['window'],1-a['overlap'],1-a['overlap']*a['share']/g['base']['share']])
         sim.append((r['family'],arr))
        dev=np.array([a for f,a in sim if f=='grating']).reshape(-1,5)
        test=np.array([a for f,a in sim if f!='grating'])
        err=np.array([np.abs(test[:,:,0]-test[:,:,i]*np.linalg.lstsq(dev[:,i:i+1],dev[:,0],rcond=None)[0][0]).mean(1) for i in range(1,5)])
        print('C46',err.mean(1),np.quantile(np.random.default_rng(42).choice(err[2]-err[0],(10000,24)).mean(1),[.025,.975]))
        for v in range(2):
         for ph in [0,300,900]:
          x=np.array([r['scores'] for r in j(F/'synthetic_check.json')['records'] if r['visible']==v and r['photons']==ph])
          print('C49',v,ph,(x[:,0]>x[:,1:].max(1)).sum(0))
        with zipfile.ZipFile('report/C48_stats_candidate.zip') as z:
         rows=list(csv.DictReader(io.StringIO(z.read('fields.csv').decode())))
         for i,r in enumerate(rows):
          assert int(r['seed'])==[42,123,2026][i%3]
         print('C48 delta',np.mean([float(r['hifi_Aniso_HF15'])-float(r['hifi_Two_HF15'])-float(r['classic_Aniso_HF15'])+float(r['classic_Two_HF15']) for r in rows]))
        a=j(P/'runs.json')['SIM']['runs']; corr=[x for v in a for x in v['corrections']]
        assert sorted(tuple(x[t[1]] for t in q('pragma table_info(sim_run_corrections)')) for x in corr)==q('select * from sim_run_corrections order by id')
        print('corrections',len(corr))
        ids={}
        for p in files(A/'c30')+files(A/'c31')+files(A.parent/'c31_results')+files(A.parent/'c32_results')+files(A/'c33')+[next(f for f in files(n) if f.name.startswith('c50_aniso')) for n in [C,C/'s123',C/'s2026']]:
         a=j(p)
         if type(a)!=dict or 'biosr4_val_rows' not in a or 'run_id' not in a:continue
         i=a['run_id']
         r={n:(v,w) for n,v,w in q(f"select sample_name,model_psnr,model_ssim from sim_metrics where run_id={i} and eval_split='biosr4_val'")}
         ids[i]=max(max(abs(np.subtract(r[v['file']],[v['psnr'],v['ssim']]))) for v in a['biosr4_val_rows'])
        print('rechecked',sorted(ids),max(ids.values()))
        for k,base in [([166,210,212],groups['Full_MW']),(groups['MW_no_hf'],groups['Full_MW'])]:
         def score(id):
          return np.array(q(f"select model_psnr,model_ssim from sim_metrics where run_id={id} and eval_split='biosr4_val' order by sample_name"))
         print('CA',k,np.array([score(i)-score(l) for i,l in zip(k,base)]).mean((0,1)))
        for tag in ['snr_low','snr_very_low']:
         vals=[]
         for l in [166,210,212,199,200,211,167,192,196]:
          r=next(j(p) for p in files(A/'c33')+files(A.parent/'c32_results') if p.name.startswith(('c33_','c32_')) and j(p).get('run_id')==l)
          vals.append(np.mean([f['psnr'] for f in r['val_stress_rows'][tag]]))
         print(tag,vals,np.reshape(vals,(3,3)).mean(1))
        for s in ['val','snr_low','snr_very_low']:
         for k in ['single_w005_retrain','single_w018_retrain','single_w050_retrain']:
          rows=[j(p)['scores'] for p in files(A/'c39/fields'/s)]
          g=np.array([[r['mw_no_hf_retrain_s'+str(i)]['psnr']-r[k+'_s'+str(i)]['psnr'] for i in [42,123,2026]] for r in rows])
          print('adjusted',s,k,np.quantile(np.random.default_rng(42).choice(g.mean(1),(10000,len(g))).mean(1),[.025/3,1-.025/3]))
        rr=[j(p) for p in files(P/'response')]
        for k in ['Two','Aniso','C50']:
         a=np.array([[[y['cosine'] for y in x['scores'][k]] for x in r['rows']] for r in rr]).mean(2)
         d=np.column_stack([a[:,0]]+[a[:,i:i+2].mean(1) for i in [7,15,23]])
         if k=='Aniso':b=d
         if k=='C50':print('end gaps',np.quantile((d-b)[np.random.default_rng(42).integers(0,18,(10000,18))].mean(1),[.025,.975],0))
         x=d[:,0:1]-d[:,1:];print('drops',k,np.quantile(x[np.random.default_rng(42).integers(0,18,(10000,18))].mean(1),[.025,.975],0))
        x=tifffile.imread(data/'val/raw/CCPs_Cell_047_level_04.tif')
        print('c24',np.percentile(x,5),x.max(),np.ptp(x.reshape(3,-1).mean(1))/x.mean())
        for label in ['single18','MW_no_hf']:
         for s in ['triad','prior']:
          for arm in [label,'Two']:
           print(label,s,arm,np.mean([[j(p)['scores'][s][arm][k] for k in [label,'Two']] for p in files(B/'exchange')],(0,2)))

        # C53. Verify original sensor frames and calculate passband support.
        sys.path.insert(0,str(T.resolve()))
        from bsim_c53_data import ZIP,MD5,array
        assert hashlib.md5(ZIP.read_bytes()).hexdigest()==MD5
        roi=set()
        y,x=np.meshgrid(np.fft.fftfreq(512),np.fft.fftfreq(512)); r=np.hypot(x,y); fc=1.3*.065/.68
        cov=[]
        with zipfile.ZipFile(ZIP) as z:
         for name,meta in j(D/'inputs.json').items():
          p=meta['prefix'];attrs=json.loads(z.read(p+'/.zattrs'));a,b,c,d=attrs['roi'];roi.add((a,b,c,d));t=meta['time']
          folder=p.split('/')[0]+'/sim_odt.zarr/cam1/'+name[:-3]
          dt=json.loads(z.read(folder+'/.zarray'))['dtype']
          cam=np.stack([np.frombuffer(z.read(folder+f'/0.{t}.0.0.{i}.0.0'),dtype=dt).reshape(2048,2048)[a:b,c:d] for i in range(9)])
          raw=tifffile.imread(data/'external_c53/raw'/(name+'.tif'))
          assert np.array_equal(raw,cam) and np.array_equal(raw,array(z,p+'/imgs_raw').reshape(2,9,256,256)[t])
          k=np.array(attrs['frqs'])[:,::-1]*.065/2;mask=r<=fc
          for ky,kx in k:
           for u in [1,-1]:mask|=np.hypot(x-u*ky,y-u*kx)<=fc
          cov.append([mask[(r>=l)&(r<=h)].mean() for l,h in [(.13,.2),(.15,.3),(.22,.34)]])
          assert np.allclose(cov[-1],np.array(j(D/'support'/(name+'.json'))['coverage'])[[0,2,3]])
        print('roi',roi,'coverage',np.mean(cov,0))
        for sub in ['fields','support']:
         rows=[j(p) for p in files(D/sub)]
         for ref in ['wiener','fista']:
          means=[]
          for src in rows[0]['scores']:
           a=np.array([[[v[ref] for v in r['scores'][src][k]] for k in ['Two','Aniso','C50']] for r in rows])
           means.append(a.mean((0,2)))
          print(sub,ref,rows[0]['scores'].keys(),np.round(means,6)[:,:,0])
          dif=np.diff(means,axis=1)
          print('int',dif[1]-dif[0])
    db.close()


if __name__ == '__main__':
    run_review()
