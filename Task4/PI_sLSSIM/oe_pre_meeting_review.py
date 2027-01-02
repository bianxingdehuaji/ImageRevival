"""Read frozen evidence only. --export creates new files exclusively."""
from pathlib import Path
import argparse,csv,hashlib,itertools,json
import numpy as np
root=Path(__file__).resolve().parents[2]
r=root/'output/Task4/PI_sLSSIM/archive_records'
out=r/'oe_pre_meeting/reviewer'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(v):
    if not v: raise ValueError('Evidence mismatch')
def main(export):
    seal=r/'oe_v22_a01/SHA256SUMS.txt'
    check(sha(seal)=='9dfea69d79d97226d19cf58aec5fb0f04a91d43f4d57375427e5931034bd8786')
    lines=seal.read_text(encoding='utf-8-sig').splitlines()
    check(len(lines)==718 and all(sha(root/p)==h for h,p in (line.split('  ',1) for line in lines)))
    m=['Two','Aniso','MW_no_hf','Full_MW']
    src=['classic','triad','hifi']
    seeds=[42,123,2026]
    bridge=r/'c44_oe_bridge'
    man=read(bridge/'manifest.json')
    check(man['db']=='b177b225df4a8082d1d4c6cfc18a5678ee15009c7a8f8a46ee95ab4a639114e5')
    check(sha(root/'db/sim_experiments.db')=='1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643')
    check(sha(root/'db/experiments.db')=='d0e7fec24ef81627486123cd343c7d21e65d31b6adc19ffd0c8db25f95b0764a')
    check(man['seeds']==seeds and man['code']==sha(root/'Task4/PI_sLSSIM/audit_c44_bridge.py'))
    for model,group in zip(m,[[138,141,142],[173,195,197],[167,192,196],[199,200,211]]):
        check(man['runs'][model]==group)
        for n,seed in zip(group,seeds):
            w=man['models'][str(n)]
            check(w['seed']==seed and sha(root/w['path'])==w['sha'])
    folders=dict(C20='external_biotisr',BioSR_MT='biosr4/val',CCPs='external_c38',Lysosomes='external_c38')
    rows={s:[] for s in folders}
    trace=[];pairs=[];choices=[];examples=[]
    hist=read(r/'oe_v22_reviewer/review.json')['transfers']
    for p in sorted((r/'c46_49_pilot/real').glob('*.tif.json')):
        x=read(p);s=x['split'];f=x['file'];n=p.name
        check(f+'.json'==n and sha(root/'Task4/PI_sLSSIM/audit_c47_frozen.py')==x['code'])
        b=bridge/s/n; h=r/'c36/hifi_transfer'/n; z=read(b)
        check(z['stamp']==sha(bridge/'manifest.json'))
        check(z['file']==read(h)['file']==f and sha(b)==x['source'] and sha(h)==z['source'])
        for key in ['raw','gt']:
            check(sha(root/'datasets/Task4'/folders[s]/key/f)==z[key])
        ks=[read(h)['k']]
        if s in ('C20','BioSR_MT'):
            c=read(r/'c36/reverse'/n);u=read(r/'c36'/n)['half']
            check(c['file']==read(r/'c36'/n)['file']==f)
            check(c['code']==sha(root/'Task4/PI_sLSSIM/audit_c36_reverse.py'))
            check(read(r/'c36'/n)['code']==sha(root/'Task4/PI_sLSSIM/audit_c36_carrier.py'))
            ks.extend([c['classic_k'],u['k']])
            old=[[a[t.lower()] for t in m[:2]] for a in (c,u)]
        else:
            e=read(r/'c38/exchange'/n)
            check(e['file']==f and e['code']==sha(root/'Task4/PI_sLSSIM/audit_c38_exchange.py'))
            ks.extend([e['classic_k'],e['triad_k']])
            old=[e[t] for t in src[:2]]
            ext=read(r/'c38/external'/n)['scores']
            check(old[1][1]==[[ext[str(q)][k] for k in ('hf','sr_frc')] for q in [173,195,197]])
        for k,a in zip(['hifi','classic','triad'],ks):
            check(a==x['k'][k] and np.shape(a)==(3,2) and np.isfinite(a).all())
        for k,a in zip(src[:2],old):
            check(a==[x['scores'][k][t] for t in m[:2]])
        check(all(x['scores']['hifi'][t]==z['scores']['original'][t] for t in m))
        rows[s].append(x)
        trace.append(dict(split=s,file=f,raw=z['raw'],gt=z['gt'],c47=sha(p),c44=sha(b),hifi=sha(h)))
    for s,N in dict(C20=44,CCPs=12,Lysosomes=12,BioSR_MT=8).items():
        rr=rows[s];names=[x['file'] for x in rr]
        check(len(rr)==len(set(names))==N)
        if s=='C20': check({int(t.split('_')[2]) for t in names}==set(range(1,56))-set(range(1,56,6))-{54})
        X=np.array([[[x['scores'][k][t] for t in m] for k in src] for x in rr])
        check(X.shape==(N,3,4,3,2) and np.isfinite(X).all() and abs(X).max()<=1)
        if s in ['C20','Lysosomes']:
            g=(X[:,:,1,:,0]-X[:,:,0,:,0]).mean(2)
            v=g[:,2]-g[:,0];pn=(g[:,0]>0)&(g[:,2]<0)
            both=(X[:,2,:2,:,0].mean(2)>X[:,0,:2,:,0].mean(2)).all(1)
            for k,mask in ([('both_flip',both&(g[:,0]*g[:,2]<0)),('nonPN',~pn)] if s=='C20' else [('all',np.ones(N,bool))]):
                med=np.median(v[mask]);d=abs(v-med)
                ids=np.where(mask&(d<=d[mask].min()+1e-12))[0];i=ids[0]
                examples.append(dict(split=s,group=k,n=int(mask.sum()),median=med,tied='|'.join(names[q] for q in ids),selected=names[i],I=v[i],seed42G_C=X[i,0,1,0,0]-X[i,0,0,0,0],seed42G_H=X[i,2,1,0,0]-X[i,2,0,0,0]))
        for band,seed in itertools.product(range(2),range(-1,3)):
            y=X[:,:,:,:,band].mean(3) if seed==-1 else X[:,:,:,seed,band]
            for a,b in itertools.permutations(range(3),2):
                base=dict(split=s,n=N,band=[15,22][band],seed='avg' if seed==-1 else seeds[seed],start=src[a],end=src[b])
                for i,j in itertools.combinations(range(4),2):
                    g=y[:,:,j]-y[:,:,i];u=g[:,a];v=g[:,b];I=v-u
                    L=(g.sum(0)-g)/(N-1)
                    t=y[:,b,j]-y[:,a,j];w=y[:,b,i]-y[:,a,i]
                    both=(t>0)&(w>0);flip=u*v<0
                    pairs.append(dict(**base,left=m[j],right=m[i],left0=y[:,a,j].mean(),left1=y[:,b,j].mean(),right0=y[:,a,i].mean(),right1=y[:,b,i].mean(),gainL=t.mean(),gainR=w.mean(),G0=u.mean(),G1=v.mean(),interaction=I.mean(),positiveI=sum(I>0),zeroI=sum(I==0),win0=sum(u>0),win1=sum(v>0),ties0=sum(u==0),ties1=sum(v==0),PN=sum((u>0)&flip),NP=sum((u<0)&flip),both=sum(both),bothFlip=sum(both&flip),looMin0=L[:,a].min(),looMax0=L[:,a].max(),looMin1=L[:,b].min(),looMax1=L[:,b].max()))
                if s!='C20':continue
                for size in (2,4):
                    z=y[:,:,:size];lo=z.sum(0)-z
                    check((lo==lo.max(2,keepdims=True)).sum(2).max()==1)
                    ca,cb=z.mean(0).argmax(1)[[a,b]]
                    sa,sb=lo.argmax(2)[:,[a,b]].T
                    old=z[np.arange(N),b,sa];diff=old-z[np.arange(N),b,sb]
                    fixed=z[:,b,ca]-z[:,b,cb]
                    data=dict(selected_model=m[ca],deploy_optimal_model=m[cb],fixed_group_regret_hf15=fixed.mean(),loo_out_of_sample_regret_hf15=diff.mean(),loo_suboptimal_fields=int(sum(diff<0)),vs_per_field_oracle_hf15=(old-z[:,b].max(1)).mean(),fold_changes=int(sum((sa!=ca)|(sb!=cb))))
                    if seed==-1 and band==0:
                        h=hist[f'{size}_all_44_select_{src[a]}__deploy_{src[b]}']
                        for k,val in data.items():check(val==h[k] if isinstance(val,str) else abs(val-h[k])<1e-12)
                    choices.append(dict(**base,pool=size,**{k.replace('_hf15',''):v for k,v in data.items()}))
    print(len(trace),len(pairs),len(choices),examples)
    if export:
        out.mkdir(parents=True,exist_ok=True)
        for name,data in dict(trace=trace,pairs=pairs,choices=choices,examples=examples).items():
            with (out/(name+'.csv')).open('x',encoding='utf-8',newline='') as fp:
                w=csv.DictWriter(fp,fieldnames=data[0]);w.writeheader();w.writerows(data)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--export',action='store_true')
    main(ap.parse_args().export)
