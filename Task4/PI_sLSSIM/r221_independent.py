"""R221 examiner. No project imports or model execution. Stdout only."""
import csv
import hashlib
import json
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'datasets/Task4'
A = ROOT/'output/Task4/PI_sLSSIM/archive_records'
B = A/'r221_look_back_II'
V, R, C, F = (B/x for x in ('v1','review_01','closure_02','final_03'))
db = sqlite3.connect((ROOT/'db/sim_experiments.db').as_uri()+'?mode=ro', uri=True)
db.row_factory = sqlite3.Row
SQL = {x['run_id']:dict(x) for x in db.execute('select * from sim_runs')}
SEEDS = (42,123,2026)
IDS = [(17,94,100),(122,123,124),(136,152,153),(138,141,142),(139,156,157),
       (140,143,144),(199,200,211),(167,192,196),(168,194,198),(173,195,197),(219,221,220)]
seedmap = {r:s for triple in IDS for r,s in zip(triple,SEEDS)}

def js(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))

def csvrows(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))

def sha(f):
    with f.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()

def replay():
    for f in sorted(V.glob('lb0[45]_c*.json')):
        yield f.name[5:8],js(f)['rows']

def identities():
    import tifffile
    print('SQL',len(SQL),max(SQL),db.execute('select count(*) from sim_metrics').fetchone()[0])
    for folder in (R,C,F):
        manifest=js(folder/'manifest.json')
        print(folder.name,len(manifest),[k for k,h in manifest.items() if not (ROOT/k).is_file() or sha(ROOT/k)!=h])
    data={}
    for split in ['train','biosr4/train','val','biosr4/val','external_biotisr','external_c38','val_stress/snr_very_low']:
        records={}
        for path in sorted((DATA/split/'raw').glob('*.tif')):
            line=[path.name.split('_level')[0].replace('-','').lower()]
            for p in [path,DATA/split/'gt'/path.name]:
                arr=tifffile.imread(p)
                line.extend([sha(p),hashlib.sha256(np.ascontiguousarray(arr)).hexdigest(),p.stat().st_ino])
            records[path.name]=line
        data[split]=records
        print(split,len(records),[len(set(x)) for x in zip(*records.values())],Counter(Counter(x[0] for x in records.values()).values()))
        for other,rr in data.items():
            if other!=split:
                print(other,'overlap rows in',split,[sum(t in set(y) for t in x) for x,y in zip(zip(*records.values()),zip(*rr.values()))])
    ext=data['external_biotisr']
    print('049 vs 054', [u==v for u,v in zip(*(ext[f'Microtubules_Cell_{i:03d}_level_02.tif'] for i in (49,54)))])
    runs=js(V/'lb03_training_splits.json')['runs']
    hashes={x['run_id']:x['ckpt_sha256'] for x in runs}
    for group in js(V/'replay_protocol.json')['weights'].values():
        for x in group:
            assert x['sha256']==hashes[x['run_id']] and Path(x['ckpt_path'])==Path(SQL[x['run_id']]['ckpt_path'])
    print('protocol',list(js(V/'replay_protocol.json')['weights']))
    for tag,rows in replay():
        src=data[dict(c23='val',c39='val_stress/snr_very_low',c20='external_biotisr',c41='external_biotisr',c52='biosr4/val')[tag]]
        print(tag,len(rows),'excluded',sorted(set(src)-{x['field'] for x in rows}))
        for x in rows:
            r=x['run_id']
            assert seedmap[r]==x['seed'] and hashes[r]==x['ckpt_sha256']
            assert src[x['field']][2::3]==[x['raw_sha256'],x['gt_sha256']]
    weights()

def weights():
    hashes={x['run_id']:x['ckpt_sha256'] for x in js(V/'lb03_training_splits.json')['runs']}
    import torch
    for r in sorted(set(hashes)|set(seedmap)|{x['run'] for x in js(C/'optics_1224.json')['rows']}):
        path=ROOT/SQL[r]['ckpt_path']
        h=sha(path)
        if r in hashes:
            assert hashes[r]==h
        if r in seedmap:
            assert re.search(r'(?:_s|seed=)'+str(seedmap[r])+r'\b',SQL[r]['model_name']+' '+SQL[r]['loss_config'])
        obj=torch.load(path,map_location='meta',weights_only=True)
        print(r,SQL[r]['model_name'],path.name,h, {k:obj[k] for k in obj if 'sha' in k or k in ['seed','arm','best_epoch']}, sorted(k for k in obj if 'sha' in k))


def signp(n,k):
    if n:
        from scipy.stats import binomtest
        return binomtest(int(k),int(n)).pvalue

def families():
    rows=csvrows(A/'r221_R/families_full_and_no_s42.csv')
    seen=defaultdict(list)
    print('families',Counter(r['family'] for r in rows))
    for tag in ['full','no_s42']:
        p={}
        for i,r in enumerate(rows):
            n=int(r['n_fields'])-int(r[tag+'_zeros'])
            p[i]=signp(n,int(r[tag+'_wins']))
            assert abs(p[i]-float(r[tag+'_sign_p']))<1e-10
            if r['duplicate_of']:
                z=next(q for q in rows if q['family']+':'+q['contrast']==r['duplicate_of'])
                assert abs(float(z[tag+'_mean'])-float(r[tag+'_mean']))<1e-6
        for t in sorted({q['family'] for q in rows})+['all122','unique117']:
            ids=sorted([i for i,r in enumerate(rows) if t=='all122' or (t=='unique117' and not r['duplicate_of']) or t==r['family']],key=p.get)
            col=tag+'_holm_'+(t if t in ('all122','unique117') else 'family')
            prev=0
            for count,i in enumerate(ids):
                prev=min(1,max(prev,(len(ids)-count)*p[i]))
                assert abs(prev-float(rows[i][col]))<1e-10
                seen[i].append(prev<.05)
            print(tag,t,len(ids),sum(float(rows[i][col])<.05 for i in ids))
    sensitive=[[rows[i]['family'],rows[i]['contrast']] for i in sorted(seen) if len(set(seen[i]))>1]
    assert sensitive==js(A/'r221_used_evidence/v1/sensitivity.json')['threshold']
    print('sensitive',len(sensitive))

def tests():
    series=defaultdict(dict)
    def emit(label,ver,f,v):
        assert f not in series[label,ver]
        series[label,ver][f]=np.array(v)
    prior=js(R/'replay.json')
    for tag,rows in replay():
        ref=next(t for k,t in prior.items() if tag in k)
        bad=Counter()
        alarms=[]
        d={}
        for x in rows:
            f=x['field']
            key=f,x['run_id'],x.get('cond','')
            assert key not in d
            d[key]=x
            fail=[]
            for k,val in x['old'].items():
                if abs(x['replay'][k]-val)>(.001 if k=='psnr' else .0001):
                    bad[k]+=1
                    fail.append(k)
            if fail:
                alarms.append(x)
        print(tag,len(d),bad,len(alarms),Counter(x['model'] for x in alarms),Counter(x['field'].split('_')[0] for x in alarms))
        assert len(alarms)==ref['alert_rows'] and all(bad[k]==n for k,n in ref['counts'].items())
        names=sorted({k[0] for k in d})
        if tag=='c23':
            for x in js(C/'c23/fresh.json')['rows']:
                assert x['replay']==d[x['field'],x['run_id'],'']['replay']
                q=db.execute('select model_psnr,model_ssim from sim_metrics where run_id=? and sample_name=?',(x['run_id'],x['field'])).fetchone()
                assert list(q)==[x['old'][k] for k in ['psnr','ssim']]
        if tag=='c52':
            for metric in ['psnr','ssim','hf15','hf22']:
                e=np.array([x['replay'][metric]-x['old'][metric] for x in rows])
                print('C52 drift',metric,'mean/maxabs/negative/positive',e.mean(),abs(e).max(),sum(e<0),sum(e>0))
            counts=Counter(x['field'] for x in alarms)
            print('alarms per field',len(counts),counts)
        for ver in ['old','replay']:
            aux=[]
            for f in names:
                def val(i,s='',k='hf15'):
                    return np.array([d[f,r,s][ver][k] for r in IDS[i]])
                def add(name,z):
                    emit(name,ver,f,z)
                if tag=='c23':
                    add('Full9-DC3 PSNR',val(0,k='psnr')-val(1,k='psnr'))
                if tag=='c39':
                    for k in rows[0][ver]:
                        add('C39 MW-S50 '+k,val(7,k=k)-val(8,k=k))
                if tag=='c41':
                    h=np.array(js(A/'c36/hifi_transfer'/(f+'.json'))['k'])
                    for s in ['original','reverse','compensate']:
                        for r in IDS[9]:
                            np.testing.assert_allclose(d[f,r,s]['k_used'],h*(-1 if s=='compensate' else 1),rtol=0,atol=1e-9)
                    aux.append([val(9,s).mean() for s in ['original','reverse','compensate']])
                    for s in ['reverse','compensate']:
                        add('original-'+s+' HF15',val(9,'original')-val(9,s))
                if tag=='c20':
                    for s,path in [('classic','reverse'),('hifi','hifi_transfer')]:
                        src=js(A/'c36'/path/(f+'.json'))
                        for i,model in [(3,'two'),(9,'aniso')]:
                            for r in IDS[i]:
                                np.testing.assert_allclose(d[f,r,s]['k_used'],src.get('k',src.get('classic_k')),rtol=0,atol=1e-9)
                            if ver=='old':
                                assert np.array_equal(val(i,s),np.array(src[model])[:,0])
                    t,u,m,n=[val(i,s) for i in [3,9] for s in ['classic','hifi']]
                    add('Two HiFi-Classic HF15',u-t)
                    add('Aniso HiFi-Classic HF15',n-m)
                    add('C20 I HF15',n-m-(u-t))
                    aux.append([z.mean() for z in [t,u,m,n]]+[np.mean(val(9,s,'hf22')-val(3,s,'hf22')) for s in ['classic','hifi']])
                if tag=='c52':
                    src=js(A/'c52_cross/fields'/(f+'.json'))
                    effects=[]
                    for s in ['classic','triad','hifi']:
                        for j in [0,1]:
                            for h,r in enumerate(IDS[9+j]):
                                x=d[f,r,s]
                                np.testing.assert_allclose(x['k_used'],src['k'][s],rtol=0,atol=1e-9)
                                assert [x['old'][k] for k in ('psnr','ssim','hf15','hf22')]==src['scores'][s][j][h]
                        z=val(10,s,'psnr')-val(9,s,'psnr')
                        add('C50-Aniso '+s+' PSNR',z)
                        effects.append(z)
                    z=effects[0]-effects[1]
                    add('C52 I PSNR',z)
                    if f.startswith('ER_'):
                        add('C52 I PSNR ER',z)
                    if f.startswith('Microtubules_Cell_048'):
                        print('048',ver,np.mean(val(10,'triad','hf22')-val(9,'triad','hf22')))
                    aux.append([np.mean(val(i,s,'psnr')) for i in [9,10] for s in ['classic','triad','hifi']])
            if aux:
                mat=np.array(aux)
                print(tag,ver,'mean',mat.mean(0))
                if tag=='c20':
                    t,u,m,n=mat[:,:4].T
                    g=m-t
                    h=n-u
                    print('flips',sum((g>0)&(h<0)),sum((g<0)&(h>0)),sum(g*h>0),'both',sum((u>t)&(n>m)),'reverse',np.array(names)[(g<0)&(h>0)])
                    print('counter-I',np.array(names)[h>g])
                    for eps in [0,.005,.01,.02]:
                        print('flip beyond',eps,sum((g*h<0)&(np.minimum(abs(g),abs(h))>eps)))
                    if ver=='replay':
                        c20=dict(zip(names,h-g))
    for group in ['original','extra']:
        rec=[js(f) for f in sorted((A/'c43/fields').glob('*.json')) if (js(f)['group']=='original')==(group=='original')]
        arr=[]
        for r in rec:
            x=np.asarray(r['scores'])
            z=np.mean(x[:,0]-x[:,1],axis=0)
            arr.append(z)
            if group=='original':
                for k,v in zip('PSNR SSIM Pearson HF15 HF22'.split(),z.T):
                    emit('C43 MW-S50 '+k,'C43 original other draws',r['name'],v)
        print('C43',group,len(rec),np.mean(arr,axis=(0,1)))
    sources(series,c20)
    summaries=csvrows(F/'summary.csv')
    fields=csvrows(F/'fields.csv')
    assert len(fields)==sum(map(len,series.values()))==1164 and len(summaries)==2*len(series)==80
    for (label,ver),res in series.items():
        names=sorted(res)
        x=np.stack([res[n] for n in names])
        match=lambda r:r['contrast']==label and r['version']==ver
        table={r['field']:r for r in fields if match(r)}
        n=len(names)
        for skip,tag in enumerate(['all','no42']):
            z=x[:,skip:].mean(1)
            loo=np.array([np.delete(z,i).mean() for i in range(n)])
            r,=[r for r in summaries if match(r) and r['seeds']==tag]
            a,b=sum(z>0),sum(z<0)
            p=signp(a+b,a)
            m=3 if label.startswith('C39') and not label.endswith('_new') else 1
            idx=np.random.default_rng(42).integers(n,size=(10000,n))
            lo,hi=np.percentile(z[idx].mean(axis=1),[2.5/m,100-2.5/m])
            for k,val in dict(n=n,positive=a,negative=b,tie=n-a-b,mean=z.mean(),median=np.median(z),lo=lo,hi=hi,loo_min=min(loo),loo_max=max(loo),ci_level=1-.05/m).items():
                assert abs(float(r[k])-val)<1e-11,(label,k,val)
            assert (p is None and not r['exact_sign_p_raw']) or abs(float(r['exact_sign_p_raw'])-p)<1e-11
            assert r['counter_to_mean']=='|'.join(t for t,u in zip(names,z) if u*z.mean()<0)
            if not skip:
                q=np.array([[float(table[t][k]) for k in 'seed42 seed123 seed2026 mean no42 sign omit_field_mean'.split()] for t in names])
                np.testing.assert_allclose(q,np.column_stack((x,z,x[:,1:].mean(1),np.sign(z),loo)),atol=1e-11,rtol=0)
                print(ver,label,n,z.mean(),a,b,lo,hi,p,min(loo),max(loo),x.mean(0))
    print('field and summary comparison passed')

def sources(series,c20):
    prior=np.array([[178.5,16],[103,-146],[-76,-162.5]])/1004
    ext={x['field']:x for x in js(R/'selection.json')}
    for s in ('C20','BioSR_MT','CCPs','Lysosomes','B'):
        bs=s=='B'
        folder=A/('c53_bsim/fields' if bs else 'c46_49_pilot/real')
        n=512 if bs else 1004
        vals=[]
        gaps=[]
        names=[]
        for path in sorted(folder.glob('*.json')):
            row=js(path)
            if not bs and row['split']!=s:
                continue
            f=path.stem+'.tif' if bs else row['file']
            names.append(f)
            k=row['k']
            c,h=map(np.array,[k['classic'],k['hifi']])
            if bs:
                params=js(A/'c53_bsim/params'/(f+'.json'))['default']
                peaks=row['peaks']['hifi']
            else:
                params=js(A/('c35/hifi' if f.startswith('Micro') else 'c38/hifi')/path.name)['params']
                hi=js(A/'c36/hifi_transfer'/path.name)
                peaks=hi['sign_peaks']
                assert hi['k']==k['hifi']
                assert js(A/('c36/reverse' if f.startswith('Micro') else 'c38/exchange')/path.name)['classic_k']==k['classic']
            for i,(u,v,p,w) in enumerate(zip(c,h,params,peaks,strict=True)):
                theta=math.radians(p[0])
                expected=np.array([math.sin(theta),math.cos(theta)])*p[1]/n*(1 if w[0]>=w[1] else -1)
                assert max(abs(v-expected))<1e-9
                def angle(v):
                    return np.degrees(np.arccos(np.clip(abs(u@v)/np.linalg.norm(u)/np.linalg.norm(v),0,1)))
                off=max(abs(u-prior[i]))*n
                assert off<4.000001
                vals.append([angle(v),angle(v[::-1]),angle(v*[1,-1]),angle(v[::-1]*[1,-1]),
                    min(max(abs(v*t-prior[i]))*n for t in [-1,1])>4.000001,off>3.99999,max(w)<1.1*min(w)])
            scores=row['scores']
            if bs:
                gaps.append([[np.mean([x[ref][0] for x in scores[t][m]]) for t in ['classic','hifi'] for m in ['Two','Aniso']] for ref in ['wiener','fista']])
            else:
                gaps.append([np.mean(np.array(scores[t][m])[:,0]) for t in ['classic','hifi'] for m in ['Two','Aniso']])
                if s=='C20':
                    proj={t:np.mean(z) for t,z in row['projection'].items()}
                    choice=max(proj,key=proj.get)
                    assert choice==row['choice']==ext[f]['choice']=='triad'
                    for t in proj:
                        assert abs(proj[t]-ext[f]['projection'][t])<1e-12
                    for m in ['Two','Aniso']:
                        for t in ('triad','hifi'):
                            z=np.array(scores[choice][m])[:,0]-np.array(scores[t][m])[:,0]
                            series[m+' chosen-'+t+' HF15','C49'][f]=z
        v=np.array(vals)
        print(s,len(v),'axial/swap/mirror/rotate90',np.median(v[:,:4],0),'per axis',np.median(v[:,0].reshape(-1,3),0),'outside/edge/weak/>2',v[:,4:].sum(0),sum(v[:,0]>2))
        t,m,u,n=np.moveaxis(np.array(gaps),-1,0)
        l,h=m-t,n-u
        print('G and I',l.mean(0),h.mean(0),(h-l).mean(0),'flips',((l>0)&(h<0)).sum(0),((l<0)&(h>0)).sum(0))
        if s=='C20':
            for j in (5,6):
                mask=v[:,j].reshape(-1,3).any(1)
                z=np.array([c20[f] for f in names])
                print('strata',j,sum(mask),z[mask].mean(),z[~mask].mean())
    for m in ['Full9','Aniso','Full_MW','MW_no_hf','Two']:
        z=[]
        for folder in ['snr_low','snr_very_low']:
            records=[js(f)['scores']['original'] for f in sorted((A/'plan_c_R221'/folder).glob('*.json'))]
            z.append(np.array([[np.mean(np.array(x[q])[:,0]) for q in [m,'Two']] for x in records]))
        change=z[1]-z[0]
        print('C61',m,change.mean(0),'DID',np.mean(change[:,0]-change[:,1]))

def gratings():
    for match in [0,1]:
        sets=[js(f) for f in sorted((A/'c33').glob(f'grating_match{match}_blind1_rep*.json'))]
        print('ratio',match,max(x['dc_ac_ratio'] for r in sets for x in r['rows']))
        for label,triple in zip(['Full9','DFCAN','FullStem','EqFullStem'],[IDS[2],(137,154,155),IDS[4],IDS[5]]):
            for r in sets:
                for i in triple:
                    assert sha(ROOT/SQL[i]['ckpt_path'])==r['models'][str(i)]['sha256']
            table=np.array([[[[x['scores'][str(i)][k] for k in ('hit','margin','tie')] for x in r['rows']] for i in triple] for r in sets])
            hits,margin,ties=np.moveaxis(table,-1,0)
            assert np.array_equal(hits,margin>0)
            print(label,hits.sum(-1).tolist(),margin.mean(),ties.sum(),margin.min())
            if match and label!='DFCAN':
                z=js(F/'gratings.json')[label]
                assert hits.sum(-1).tolist()==z['hits'] and np.allclose(margin.mean(-1),z['margin'],atol=1e-12,rtol=0)

if 'scores' in sys.argv:
    families()
    gratings()
    tests()

def optics():
    import tifffile
    prev=js(R/'optics.json')['rows']
    final=js(C/'optics_1224.json')['rows']
    ix={(x['run'],x['field']):x for x in final}
    assert len(ix)==len(final)==1224
    assert all(ix[x['run'],x['field']]==x for x in prev if x['origin']!='unmeasured')
    names=sorted(p.name for p in (DATA/'biosr4/val/raw').glob('*.tif'))
    inputs={f:[sha(DATA/'biosr4/val'/k/f) for k in ['raw','gt']] for f in names}
    metrics={r['metric_id']:dict(r) for r in db.execute('select * from sim_metrics')}
    linked={(x['run_id'],x['sample_name']):x for x in metrics.values()}
    part={(x['run_id'],x['field']):x for x in js(V/'lb06_optical_metrics.json')['wf_rse_replay_rows']}
    counts=Counter()
    duplicate=[]
    scales=defaultdict(list)
    ranges={f:np.ptp(tifffile.imread(DATA/'biosr4/val/gt'/f))/65535 for f in names}
    errors=[]
    for rid in sorted({r for r,f in ix}):
        s=SQL[rid]
        digest=sha(ROOT/s['ckpt_path'])
        side=A/f'c50_optics_review/run_{rid}.json'
        if side.exists():
            old={x['sample_name']:x for x in js(side)['rows']}
        ep=A/f'c33/c33_optical_r{rid}.json'
        if ep.exists():
            ref=js(ep)
            assert ref['source_id']==rid and ref['sha256']==digest and Path(ref['ckpt_path'])==Path(s['ckpt_path'])
            ev={r['file']:r for r in ref['biosr4_val_rows']}
        for f in names:
            x=ix[rid,f]
            q=metrics[x['metric_id']]
            assert (q['run_id'],q['sample_name'],s['model_name'])==(rid,f,x['model'])
            assert q['squirrel_rse']==x['blurred_gt_residual']
            counts['blur']+=int(q['squirrel_rse'] is not None)
            if q['model_nrmse'] is not None:
                errors.append(abs(10**(-q['model_psnr']/20)/ranges[f]-q['model_nrmse']))
            src=x['origin']
            counts[src]+=1
            if src=='sidecar':
                row=old[f]
                assert row['metric_id']==x['metric_id']
                val=row['squirrel_rse']
                if ep.exists():
                    duplicate.append([abs(val-ev[f]['rse']),abs(row['model_fwhm_px']-ev[f]['model_fwhm_px']),abs(q['model_psnr']-ev[f]['psnr'])])
            elif src=='c33_eval_only':
                row=ev[f]
                eid=x['eval_run']
                assert ref['run_id']==eid and SQL[eid]['epochs']==0 and 'source='+str(rid)+';' in SQL[eid]['loss_config']
                val=row['rse']
                assert val==linked[eid,f]['squirrel_rse']
            elif src=='phaseII':
                row=part[rid,f]
                val=row['new_wf_rse_sigma2']
            else:
                proto=C/str(rid)/'protocol.json'
                meta=js(proto)
                assert meta['checkpoint']==digest and meta['input_hashes'][f]==inputs[f]
                row=js(proto.parent/'fields'/(f+'.json'))
                assert row['metric_id']==x['metric_id'] and row['protocol']==sha(proto)
                assert abs(q['model_psnr']-row['psnr'])<=.001 and abs(q['model_ssim']-row['ssim'])<=.0001
                val=row['wf_rse_sigma2']
            assert np.isfinite(val) and val==x['wf_rse_sigma2']
            for k in ['model_fwhm_px','gt_fwhm_px','rsp','sr_frc','paired_profiles']:
                z=row.get(k,row.get('new_'+k))
                if z is not None and np.isfinite(z):
                    counts[src+' '+k]+=1
            if 'rsp' in row:
                scales[f].append(val/np.sqrt(1-row['rsp']**2))
    print('optics',counts,'RSE/RSP implied WF sd/range max spread',max(np.ptp(v) for v in scales.values()))
    print('secondary C33 overlaps n,max RSE/width/PSNR delta',len(duplicate),np.max(duplicate,0),'n >1e-4',np.sum(np.array(duplicate)>1e-4,0))
    print('SQL NRMSE vs PSNR',len(errors),max(errors),sum(e>1e-4 for e in errors))
    cnt=Counter()
    for f in (A/'c38/external').glob('*.tif.json'):
        r=js(f)
        for k,v in r['scores'].items():
            eid=next(i for i in range(201,210) if SQL[i]['model_name'].endswith('_r'+k))
            q=linked[eid,r['file']]
            assert q['model_fwhm_px']==v['model_fwhm_px'] and q['squirrel_rse']==v['rse']
            for name,z in v.items():
                cnt[name]+=int(z is not None and np.isfinite(z))
            if v['model_fwhm_px'] is None:
                assert v['paired_profiles']==0
                cnt['null '+f.name.split('_')[0]]+=1
    print('C38',cnt)

def provenance():
    import torch
    groups=defaultdict(list)
    init={}
    digest={}
    for x in js(V/'lb03_training_splits.json')['runs']:
        i=x['run_id']
        state=torch.load(ROOT/SQL[i]['ckpt_path'],map_location='meta',weights_only=True)
        init[i]=state['initial_sha256']
        arg=state.get('training_args',{})
        if i<=124:
            assert arg['epochs']==arg['val_interval']
        keys=[k for k in ('batches_sha256','dc_gt_sha256','epoch_dc_gt_sha256') if state.get(k)]
        tag='C23 full inputs' if i<=124 else 'epoch loss' if 'batches_sha256' in keys else str(keys)
        groups[tag].append(i)
        if keys:
            digest[i]=state[keys[0]]
    print('metadata',dict(groups))
    for a,b in [(0,1),(9,10),(7,8)]:
        print('matched',IDS[a],IDS[b],[(init[i]==init[j],digest[i]==digest[j] if i in digest and j in digest else None) for i,j in zip(IDS[a],IDS[b])])
    rows=js(V/'lb05_c52_34.json')['rows']
    fields=csvrows(F/'fields.csv')
    for i in [0,1]:
        names=(A/f'c52_cross/shard{i}.stdout.tmp').read_text().splitlines()
        subset=[r for r in rows if r['field'] in names]
        assert len(subset)==306
        print('shard',i,'changed rows',sum(x['old']!=x['replay'] for x in subset),'I',[(ver,np.mean([float(r['mean']) for r in fields if r['field'] in names and r['contrast']=='C52 I PSNR' and r['version']==ver])) for ver in ['old','replay']])
    for x in js(V/'lb04_c39_replay.json')['rows']:
        d=js(A/'c39/fields/snr_very_low'/(x['field']+'.json'))
        name=x['arm']+'_s'+str(x['seed'])
        assert d['models'][name]==x['ckpt_sha256']
        y=d['scores'][name]
        assert [y[k] for k in ['psnr','ssim','sr_frc']]==[x['old'][k] for k in ['psnr','ssim','hf22']]
    print('C39 sources OK')

if 'optics' in sys.argv:
    optics()
    provenance()

def matrix():
    import tifffile
    fields=sorted(f.name for f in (DATA/'val/raw').glob('*.tif'))
    early={'L1':[17,94,100],'block':[92,96,102],'shuffle':[93,97,103],'pixel':[84,95,101],
           'P2':[26,114,119],'P5':[29,112,117],'P7':[31,113,118],'Hess':[20,115,120],'Sparse':[21,116,121]}
    values={}
    source={x['run_id']:x['ckpt_sha256'] for x in js(V/'lb03_training_splits.json')['runs']}
    meta=js(A/'c44_oe_bridge/manifest.json')
    assert all(source[int(i)]==x['sha'] for i,x in meta['models'].items())
    for split in ['val','snr_low','snr_very_low','mie_scattering','zernike_aberration']:
        rows=[js(A/'plan_c_R221'/split/(f+'.json')) for f in fields]
        for r in rows:
            assert r['runs']==dict(meta['runs'],C50=list(IDS[10]))
        values[split]={m:np.array([x['scores']['original'][m] for x in rows]) for m in rows[0]['runs']}
    for m in values['val']:
        def gap(split):
            q=values[split]
            return q[m]-q['Two']
        def affine(split):
            q=values[split]
            return 10*np.log10((1-q['Two'][:,:,2]**2)/(1-q[m][:,:,2]**2))
        diff=(gap('snr_very_low')-gap('snr_low')).mean(1)
        print('stress',m,diff.mean(0),'negative',sum(diff[:,0]<0),'affine',(affine('snr_very_low')-affine('snr_low')).mean())
    real=[js(p) for p in sorted((A/'c46_49_pilot/real').glob('*.tif.json'))]
    mt=[r for r in real if r['split']=='C20']
    for r in real:
        folder=DATA/({'BioSR_MT':'biosr4/val','C20':'external_biotisr'}.get(r['split'],'external_c38'))
        x=js(A/'c44_oe_bridge'/r['split']/(r['file']+'.json'))
        assert all(x[k]==sha(folder/k/r['file']) for k in ('raw','gt'))
    for f in (A/'c53_bsim/fields').glob('*.json'):
        assert js(f)['sha']==sha(DATA/'external_c53/raw'/(f.stem+'.tif'))
    for split in ['C20','CCPs','Lysosomes']:
        rr=[r for r in real if r['split']==split]
        path=DATA/('external_biotisr' if split=='C20' else 'external_c38')/'gt'
        neg=[np.mean(tifffile.imread(path/r['file'])<0) for r in rr]
        print(split,'negative GT min/median/max',np.percentile(neg,[0,50,100]))
    classic,triad,hifi=[np.array([[r['scores'][t][m] for m in ('Two','Aniso')] for r in mt])[:,:,:,0] for t in ('classic','triad','hifi')]
    def g(a):
        return (a[:,1]-a[:,0]).mean(1)
    for x in [classic,triad,hifi]:
        print('MT',x.mean((0,2)),g(x).mean(),sum(g(x)>0),'to H',sum((g(x)>0)&(g(hifi)<0)),sum((g(x)<0)&(g(hifi)>0)))
    flip=np.array([[r['scores']['flip' if r['weak'] else 'hifi'][m] for m in ('Two','Aniso')] for r in mt])[:,:,:,0]
    print('weak sign check',np.mean(g(flip)-g(classic)))
    # Actual saved scores, unmodified estimators. Cases selected on scores are descriptive only.
    for tag,y,keep in [('015',g(hifi)-g(classic),(g(classic)>0)&(g(hifi)<0))]:
        ids=np.where(keep)[0]
        center=np.median(y[ids])
        print(tag,center,[(mt[i]['file'],y[i]) for i in sorted(ids,key=lambda i:abs(y[i]-center))[:2]])
    ph=[js(A/'c41/fields'/(r['file']+'.json'))['scores'] for r in mt]
    y=np.array([np.mean(np.subtract(x['original'],x['reverse'])[:,0]) for x in ph])
    print('011',np.median(y),[(mt[i]['file'],y[i]) for i in np.argsort(abs(y-np.median(y)))[:2]])
    lookup={(r['eval_split'],r['run_id'],r['sample_name']):r['model_psnr'] for r in db.execute('select * from sim_metrics')}
    for q in [IDS[:2],[(17,),(122,)]]:
        x=np.array([[np.mean([lookup['val',i,f] for i in runs]) for runs in q] for f in fields])
        print('052',x.mean(0),fields[abs(x-x.mean(0)).sum(1).argmin()])
    d50=[]
    for r in mt:
        row=[]
        for sub in ('','s123','s2026'):
            z=js(A/'c50_classic_aniso'/sub/'external'/(r['file']+'.json'))
            row.append(np.subtract(z['hifi'],z['classic']))
        d50.append(row)
    d50=np.array(d50)
    print('C50 shift',d50.mean((0,1)))
    c52=[js(p)['scores'] for p in sorted((A/'c52_cross/fields').glob('*.json'))]
    h,j=[np.array([x[k] for x in c52])[:,:,:,0] for k in ['classic','triad']]
    core={'C52':h[:,1]-j[:,1]-(h[:,0]-j[:,0]),'native':h[:,1]-j[:,0],
          'C45':hifi[:,1]-hifi[:,0]-(classic[:,1]-classic[:,0])}
    for i in range(2):
        core['C50_'+str(i)]=d50[:,:,1,i]-d50[:,:,0,i]
    def build(fam,label):
        if fam=='core':
            return core[label]
        if fam=='structural':
            for sp in ['C20','CCPs','Lysosomes','BioSR_MT']:
                if label.startswith(sp+'_'):
                    model,band=label[len(sp)+1:].rsplit('_',1)
                    def contrast(r,t):
                        return np.subtract(r['scores'][t][model],r['scores'][t]['Two'])[:,int(band)]
                    return np.array([contrast(r,'hifi')-contrast(r,'classic') for r in real if r['split']==sp])
        if fam=='early':
            sp,pair=label.split('/')
            u,v=pair.split('-')
            return np.array([[lookup[sp,i,f]-lookup[sp,j,f] for i,j in zip(early[u],early[v])] for f in fields])
        if fam=='pressure':
            sp,pair=label.split('/')
        else:
            pair,sp=label.rsplit('_',1)
        pair,metric=pair.rsplit('_',1)
        u,v=pair.split('-')
        def delta(s):
            return (values[s][u]-values[s][v])[:,:,0 if metric=='PSNR' else 4]
        if fam=='pressure':
            return delta(sp)
        lo,hi=delta('snr_low'),delta('snr_very_low')
        return {'120':lo,'45':hi,'45-120':hi-lo}[sp]
    unique=set()
    for row in csvrows(A/'r221_R/families_full_and_no_s42.csv'):
        label=row['contrast']
        z=build(row['family'],label)
        unique.add(z.round(10).tobytes())
        assert all(abs(q-float(row['seed_'+str(seed)+'_mean']))<1e-9 for seed,q in zip(SEEDS,z.mean(0)))
        for k,tag in enumerate(['full','no_s42']):
            y=z[:,k:].mean(1)
            lo,hi=np.quantile(y[np.random.default_rng(42).integers(len(y),size=(10000,len(y)))].mean(1),[.025,.975])
            loo=(y.sum()-y)/(len(y)-1)
            for name,t in dict(mean=y.mean(),wins=sum(y>0),zeros=sum(y==0),ci_low=lo,ci_high=hi,loo_min=min(loo),loo_max=max(loo)).items():
                assert abs(float(row[tag+'_'+name])-t)<1e-9,(label,tag,name,t)
    print('122 raw contrasts checked, unique matrices',len(unique))

if 'matrix' in sys.argv:
    matrix()

def cache():
    from collections import Counter
    files={x.stem for x in (DATA/'biosr4/train/raw').glob('*.tif')}
    for folder in sorted(A.parent.glob('_c*cache')):
        groups=defaultdict(set)
        for f in folder.rglob('*.npy'):
            groups[f.parent.name].add(f.stem)
        print(folder.name,[(k,len(v),len(files-v),len(v-files)) for k,v in groups.items()])
    for name in sorted(files):
        x=js(A/'c50_classic_aniso/cache'/(name+'.json'))
        assert x['raw']==sha(DATA/'biosr4/train/raw'/x['file'])
        assert x['sha']==sha(A.parent/'_c50_classic_s42_cache'/(name+'.npy'))
    print('cache matches',len(files))
    for folder in (R,C,F):
        manifest=js(folder/'manifest.json')
        print(folder.name,len(manifest),[k for k,h in manifest.items() if not (ROOT/k).is_file() or sha(ROOT/k)!=h])
    print('v1 manifest mismatch',[k for k,h in js(V/'package/manifest_sha256.json').items() if not (ROOT/k).is_file() or sha(ROOT/k)!=h])

if 'cache' in sys.argv:
    cache()

def stress_checks():
    def stats(label,x):
        v=np.asarray(x)
        lo,hi=np.quantile(v[np.random.default_rng(42).integers(len(v),size=(10000,len(v)))].mean(1),[.025,.975])
        print(label,len(v),v.mean(),lo,hi,sum(v>0))
    sets=[js(x) for x in sorted((A/'c54_response/fields').glob('*.json'))]
    assert len(sets)==72 and all(len(r['rows'])==25 for r in sets)
    print('max C54 leakage',max(x['leak'] for x in sets))
    for mode,x in zip(['base','radius','angle','phase'],[0,4,2,1]):
        rows=[]
        for r in sets:
            if r['photons']==900 and r['mod']==.8:
                keep=[t for t in r['rows'] if t['kind']==mode and abs(t['value'])==x]
                rows.append([np.mean([z['cosine'] for t in keep for z in t['scores'][model]]) for model in ['Two','Aniso','C50']])
        t,m,h=np.array(rows).T
        print(mode,np.mean(rows,0))
        stats('C54 C50-Aniso',h-m)
        stats('C54 Aniso-Two',m-t)
    rows=js(V/'lb05_c52_34.json')['rows']
    for s in ['classic','triad','hifi']:
        r=[x for x in rows if x['cond']==s and x['run_id']==173]
        v=np.array([x['k_used'] for x in r])
        if s=='classic':
            ref=v
        else:
            delta=np.linalg.norm(v-ref,axis=2)*1004
            a=np.degrees(np.arctan2(v[:,:,0],v[:,:,1])-np.arctan2(ref[:,:,0],ref[:,:,1]))
            angle=abs((a+90)%180-90)
            print('C52 vs Classic',s,'signed-vector bins median, >4; axial median, >2',np.median(delta),sum(delta.flatten()>4),np.median(angle),sum(angle.flatten()>2))
            print('by axis medians/count>4',np.median(delta,0),(delta>4).sum(0),'all directions <=4',sum(delta.max(1)<=4))
            if s=='triad':
                print('third axis ky range',ref[:,2,0].min(),ref[:,2,0].max(),v[:,2,0].min(),v[:,2,0].max())
                print('3rd axis axial difference',np.percentile(angle[:,2],[0,50,100]))
    for ver in ['old','replay']:
        gaps={}
        for s in ['classic','triad','hifi']:
            gaps[s]=np.array([float(x['mean']) for x in csvrows(F/'fields.csv') if x['version']==ver and x['contrast']==f'C50-Aniso {s} PSNR'])
        stats(ver+' C52 H-C',gaps['hifi']-gaps['classic'])
    # Same third estimator, both networks unchanged, without the Classic prior
    arr=[js(f) for f in sorted((A/'c46_49_pilot/real').glob('Micro*02.tif.json'))]
    def gap(r,s):
        x=r['scores'][s]
        return np.mean(np.subtract(x['Aniso'],x['Two'])[:,0])
    stats('C20 H-T', [gap(r,'hifi')-gap(r,'triad') for r in arr])
    for level in ('02','04'):
        full=[]
        for p in sorted((A/'c36').glob('Micro*'+level+'.tif.json')):
            data=js(p)
            full.append([[np.mean(np.array(data[t][m])[:,0]) for m in ('two','aniso')] for t in ('half','full')])
        full=np.array(full)
        ga,gb=(full[:,:,1]-full[:,:,0]).T
        print('C36 half/full',level,full.mean(0),sum((ga>0)&(gb<0)),sum((ga<0)&(gb>0)))
        stats('full-half I',gb-ga)
        if level=='02':
            h=np.array([gap(r,'hifi') for r in arr])
            print('C36 full vs H flips',sum((gb>0)&(h<0)),sum((gb<0)&(h>0)))
            stats('H-full I',h-gb)
    for s in ['classic','triad','hifi']:
        print(s,'seed means',np.mean([np.subtract(r['scores'][s]['Aniso'],r['scores'][s]['Two'])[:,0] for r in arr],0))
    for i in ('015','011'):
        r=next(x for x in arr if '_'+i+'_' in x['file'])
        print(i,[(s,np.subtract(r['scores'][s]['Aniso'],r['scores'][s]['Two'])[:,0]) for s in ['classic','hifi']])
    for n in (512,1004):
        r=np.hypot(np.fft.fftfreq(n),np.fft.fftfreq(n)[:,None])
        print('grid counts',n,[np.sum((r>=lo)&(r<=hi)) for lo,hi in ((.15,.30),(.22,.34),(.22,.30))])

if 'stress' in sys.argv:
    stress_checks()
if __name__=='__main__' and 'identity' in sys.argv:
    identities()


def signed_reference():
    """Existing C38 scores only. Compare native pipelines, not common-k conditions."""
    for structure in ('CCPs', 'Lysosomes'):
        rows = [js(f)['scores'] for f in sorted((A/'c38/external').glob(structure+'*.tif.json'))]
        assert len(rows) == 12
        for pair in [('hf', 'hf_signed'), ('sr_frc', 'upper_signed')]:
            gaps = np.array([[np.mean([row[str(i)][k] for i in IDS[9]]) -
                              np.mean([row[str(i)][k] for i in IDS[3]]) for k in pair]
                             for row in rows])
            assert np.isfinite(gaps).all()
            print(structure, pair, 'native Aniso-Two means', gaps.mean(0),
                  'wins', (gaps > 0).sum(0), 'flips', (gaps.prod(1) < 0).sum(),
                  'max absolute shift', np.max(abs(gaps[:, 1]-gaps[:, 0])))


if __name__ == '__main__' and 'signed' in sys.argv:
    signed_reference()
