"""Summarize C20 JSON records. Resample fields, never patches or seeds."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PROJECT_ROOT=Path(__file__).resolve().parents[2]
OUT=PROJECT_ROOT/'output/Task4/PI_sLSSIM/audit_adaptive_dpr'
METHODS=['fixed4','fixed6','dc','rot','sim']
LABELS=['Fixed 4','Fixed 6','DC','Wrong phase','SIM']
def report(paths):
    rows={}
    for path in paths:
        for s in path.read_text(encoding='utf-8-sig').splitlines():
            if s.startswith('DATA '):
                d=json.loads(s[5:])
                key=d['seed'],d['cell']
                if key[1]==54:continue  # exact raw and GT duplicate of development 049
                assert key not in rows
                rows[key]=d
    seeds=sorted(set(k for k,i in rows))
    cells=sorted(set(i for k,i in rows))
    assert len(rows)==len(seeds)*len(cells)
    if len(cells)>10:
        assert seeds==[42,123,2026] and cells==[i for i in range(1,56) if (i-1)%6 and i!=54]
    def read(fn):return np.array([[fn(rows[s,c]) for c in cells] for s in seeds],float)
    base=read(lambda r:r['base'])
    print('fields',cells,'seeds',seeds,'base',base.sum(1))
    assert (base[:,:,0]==base[0,:,0]).all() and (base[:,:,2]==base[0,:,2]).all()
    n=base[:,:,2].sum()
    draws=np.random.default_rng(20).integers(0,len(cells),(10000,len(cells)))
    def ci(z):
        v=z.mean(axis=0)
        return np.quantile(v[draws].sum(1),[.025,.975]).round(3)
    for k in ('fixed41.0','fixed40.2','fixed60.125','sim0.2','dc0.2','rot0.2'):
        print('strata',k,read(lambda r:r['counts'][k]).sum((0,1)).astype(int).tolist())
    def curve(k):return read(lambda r:r['curves'][k])
    def primary(k):
        a=curve(k)
        return a[:,:,list(a[0,0,:,0]).index(.125 if k=='fixed6' else .2)]
    def metrics(a):
        return np.stack([a[...,1]-a[...,2],a[...,3],a[...,4]],-1)
    sim=metrics(primary('sim'))
    cap=sim[:,:,1].sum()
    print('cap',cap,n)
    fig,ax=plt.subplots(1,3,figsize=(14,4.5))
    for col,(k,label) in enumerate(zip(METHODS,LABELS)):
        main=primary(k)
        v=metrics(main)
        if k in ('sim','dc','rot'):
            diag=read(lambda r:r['diag'][k])
            print('oracle',k,diag.mean((0,1)).round(6), 'field correlation CI',ci(diag[:,:,0])/len(cells))
        print(k,'gain loss fp loose strict per seed',main[:,:,[1,2,3,6,7]].sum(1).astype(int).tolist(),
              'net',v[:,:,0].sum(1),'quality',main[:,:,4:6].mean((0,1)).round(7))
        diff=sim[:,:,0]-v[:,:,0]
        print('SIM-net difference',diff.sum()/len(seeds),ci(diff),'win tie loss',
              [(op(diff.sum(0),0)).sum().item() for op in (np.greater,np.equal,np.less)])
        a=curve(k);z=metrics(a);s=z.sum((0,1));s[:,2]/=len(rows)
        alpha=a[0,0,:,0]
        def select(errors,target):
            return int(np.cumprod(errors<=target+1e-9).sum())-1
        j=select(s[:,1],cap)
        mix=s[j].copy()
        if j+1<len(s):
            mix+=(cap-mix[1])/(s[j+1,1]-mix[1])*(s[j+1]-mix)
        print('pooled',k,alpha[j],s[j].round(6),'interpolation',mix.round(6))
        if k!='sim':
            # Interpolate at each draw's actual SIM false count. Reselect segment
            # on the resampled fields, keeping all three runs of a field together.
            group=z[:,:,:,:2].mean(0)
            diffs=[]
            for idx in draws:
                target=sim[:,idx,:2].mean(0).sum(0)
                grid=group[idx].sum(0)
                pos=select(grid[:,1],target[1])
                if pos+1==len(grid) and grid[pos,1]+1e-9<target[1]:continue
                est=grid[pos,0]
                if pos+1<len(grid):
                    est+=(grid[pos+1,0]-est)*(target[1]-grid[pos,1])/(grid[pos+1,1]-grid[pos,1])
                diffs.append(target[0]-est)
            if diffs:print('matched interval',k,len(diffs),np.quantile(diffs,[.025,.975]).round(2))
        chosen=[]
        for i in range(len(cells)):
            train=np.arange(len(cells))!=i
            idx=select(z[:,train,:,1].sum((0,1)),sim[:,train,1].sum())
            chosen.append(v[:,i] if k=='sim' else z[:,i,idx])
        chosen=np.stack(chosen,axis=1)
        print('LOFO',k,chosen[:,:,:2].sum((0,1)),chosen[:,:,2].mean().round(6),
              'diffCI',ci(sim[:,:,0]-chosen[:,:,0]))
        if k!='sim':
            print('grid',k,[(float(t),int(net),int(fp)) for t,(net,fp,p) in zip(alpha,s)])
        ax[0].plot(100*s[:,1]/n,s[:,0]/len(seeds),'.-',label=label)
        ax[1].scatter(100*v[:,:,1].sum()/n,v[:,:,0].sum()/len(seeds),s=54)
        ax[1].annotate(label,(100*v[:,:,1].sum()/n,v[:,:,0].sum()/len(seeds)),xytext=(5,5),textcoords='offset points',fontsize=8)
        ax[2].scatter(main[:,:,4].mean(),main[:,:,5].mean()*1000,s=54)
        ax[2].annotate(label,(main[:,:,4].mean(),main[:,:,5].mean()*1000),xytext=(4,5),textcoords='offset points',fontsize=8)
    ax[0].set_xlim(-.005,max(.12,cap*200/n))
    ax[0].set_ylim(-5,240)
    ax[0].axvline(cap*100/n,color='gray',ls=':')
    ax[0].set(xlabel='New false splits (%)',ylabel='Mean net pairs per seed',title='Strength sweep')
    ax[0].legend(fontsize=7)
    ax[1].set(xlabel='New false splits (%)',ylabel='Mean net pairs per seed',title='Frozen settings')
    ax[2].set(xlabel='Mean PSNR change (dB)',ylabel='Mean SSIM change × 1000',title='Image fidelity')
    for p in ax[1:]:p.margins(x=.5,y=.25)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True,parents=True)
    fig.savefig(OUT/('test_comparison.png' if len(cells)==44 else 'dev_comparison.png'),dpi=140)
    plt.close(fig)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('files',type=Path,nargs='+')
    report(parser.parse_args().files)

