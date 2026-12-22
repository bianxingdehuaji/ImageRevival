"""C21 paired field analysis. Run on the three complete audit_carrier stdout files."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import spearmanr
PROJECT_ROOT=Path(__file__).resolve().parents[2]
from audit_carrier import CELLS,HOLDOUT,GRID

def report(paths,appendix=None):
    data={}
    for path in paths:
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if line.startswith('DATA '):
                r=json.loads(line[5:])
                key=(r['seed'],r['cell'])
                assert key not in data
                data[key]=r
    seeds=[42,123,2026]
    assert set(data)=={(s,c) for s in seeds for c in (*CELLS,*HOLDOUT)}
    def read(fn,cells=HOLDOUT):
        a=np.asarray([[fn(data[s,c]) for c in cells] for s in seeds])
        assert np.isfinite(a).all()
        return a
    draws=np.random.default_rng(21).integers(len(HOLDOUT),size=(10000,len(HOLDOUT)))
    def ci(v):
        return np.round(np.quantile(v.mean(0)[draws].mean(1),[.025,.975]),6)
    before,after=[read(lambda r:r[k]) for k in ('pre','post')]
    for name,x in [('blind',before),('locked',after)]:
        corr=x[...,0]
        val=x[...,1]
        gate=corr>=.05
        print(name,'corr median',np.median(corr),'skill',val.mean(),ci(val.mean(2)),
              'positive',np.mean(val>0),'gate',gate.sum(),'both halves >=2 dirs',
              (gate.reshape(3,-1,2,3).sum(3).min(2)>=2).sum(1))
        print('direction skill',val.reshape(-1,3).mean(0),'fit corr vs skill',spearmanr(corr.ravel(),val.ravel()).statistic)
        print('kept/dropped',val[gate].mean(),val[~gate].mean(),'gated',np.mean(val*gate))
    delta=(after-before)[...,1].mean(2)
    print('skill diff',delta.mean(),ci(delta),'positive fields',sum(delta.mean(0)>0))
    base=read(lambda r:r['base'])
    print('base singles/deep/deep56',base.sum((0,1)))
    for k in ('4','6'):
        print('oracle',k,read(lambda r:r['oracle'][k]).sum((0,1)))
    def get(k,cells):
        a=read(lambda r:r['curves'][k],cells)
        return np.concatenate([np.zeros_like(a[:,:,:1]),a],axis=2)
    grid=np.r_[0,GRID]
    def select(v,cap):
        over=np.flatnonzero(v>cap)
        return int(over[0]-1 if len(over) else len(v)-1)
    def net(x):
        return x[...,0]-x[...,1]
    devcap=read(lambda r:r['base'][0],CELLS).sum()*.0014
    cap=base[...,0].sum()*.0014
    print('caps',devcap,cap)
    chosen={}
    for k in ('f4','f6','glob','dc','rot','old','sim'):
        dev=get(k,CELLS).sum((0,1))
        j=select(dev[:,2],devcap)
        x=get(k,HOLDOUT)
        v=x[:,:,j]
        chosen[k]=v
        sums=x.sum((0,1))
        u=select(sums[:,2],cap)
        print(k,'dev tier',grid[j],dev[j,2],'test new/lost/fp/56/net20',v.sum((0,1))[:5],
              'PSNR',round(v[...,5].mean(),6),'seed net',net(v).sum(1),'over',v[...,2].sum()>cap,
              'test grid',grid[u],sums[u,:5],'default .2',sums[7,:5])
    for k,v in chosen.items():
        diff=net(chosen['sim'])-net(v)
        print('sim minus',k,diff.sum()/3,'CI',(ci(diff)*len(HOLDOUT)).round(2))
    # Same scale for global and local is required for equal L2 norm.
    j=select(get('sim',CELLS).sum((0,1))[:,2],devcap)
    eq=get('glob',HOLDOUT)[:,:,j]
    print('equal norm at sim setting',eq.sum((0,1))[:5],
          'diffCI',ci(net(chosen['sim'])-net(eq))*len(HOLDOUT))
    print('positive de novo only CI vs fixed6',ci(chosen['sim'][...,0]-chosen['f6'][...,0])*len(HOLDOUT))
    if appendix is not None:
        with appendix.open('x',encoding='utf-8') as f:
            print('# C21 逐视野复核表',file=f)
            print('',file=f)
            print('[主报告](2026-12-22_Task4_C21.md) · 44 视野 × 3 种子。S 为半区和方向均值，以百分数计。N 为单峰数，D 为基线谷深低于 10% 的参考峰对数。三元组为严格新增 / 原命中损失 / 新增误拆。各列按开发集选择，等范数列沿用 SIM 缩放。',file=f)
            print('',file=f)
            print('|视野|种子|N|D|旧 S|固定 S|固定4|固定6|等范数|旧版|DC|错相|新 SIM|',file=f)
            print('|'+'---|'*13,file=f)
            for i,c in enumerate(HOLDOUT):
                for si,seed in enumerate(seeds):
                    cols=[f'{c:03}',seed,*base[si,i,:2]]+[f'{v[si,i,:,1].mean()*100:.5f}' for v in (before,after)]
                    for k in ('f4','f6','glob','old','dc','rot','sim'):
                        a=eq if k=='glob' else chosen[k]
                        cols.append('/'.join(str(int(z)) for z in a[si,i,:3]))
                    print('|'+'|'.join(map(str,cols))+'|',file=f)
    # Secondary descriptive estimate. Recompute all brackets within each field draw.
    # No extrapolation. Each method independently reaches the nominal budget.
    matched={}
    gains={}
    for k in chosen:
        table=get(k,HOLDOUT).mean(0)
        sample=np.vstack([np.arange(len(HOLDOUT)),draws])
        goal=base.mean(0)[:,0][sample].sum(1)*.0014
        curve=table[sample].sum(1)
        valid=curve[:,:,2]>goal[:,None]
        hi=np.where(valid.any(1),valid.argmax(1),len(grid)-1)
        ii=np.arange(len(hi))
        left=curve[ii,hi-1]
        right=curve[ii,hi]
        t=(goal-left[:,2])/np.maximum(1e-10,right[:,2]-left[:,2])
        pred=left+t[:,None]*(right-left)
        pred[~valid.any(1)&(right[:,2]<goal)]=np.nan
        matched[k]=net(pred)
        gains[k]=pred[:,0]
        print('matched',k,'per seed',pred[0,:5].round(2),'net',round(net(pred)[0],2),
              'PSNR',round(pred[0,5]/len(HOLDOUT),6))
    for k in chosen:
        g=gains['sim']-gains[k]
        print('gains vs',k,g[0],np.nanquantile(g[1:],[.025,.975]))
        diff=matched['sim']-matched[k]
        ok=np.isfinite(diff[1:])
        if ok.any():
            print('paired vs',k,round(diff[0],2),ok.sum(),np.quantile(diff[1:][ok],[.025,.975]).round(2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    fig.suptitle('C21   |   BioTISR microtubules   ·   44 reused fields, 3 frozen models',fontsize=15)
    x,y=[z[...,1].mean((0,2))*100 for z in (before,after)]
    low=min(x.min(),y.min(),0)
    high=max(x.max(),y.max())
    ax[0].plot([low,high],[low,high],'--',color='0.6')
    ax[0].scatter(x,y,c=np.where(y>x,'#007c77','#d45d24'),s=24)
    ax[0].set(title='Cross-region AC prediction',xlabel='Blind skill (%)',ylabel='Locked skill (%)',xlim=(low-.1,high+.1),ylim=(low-.1,high+.1))
    for k,label in [('f4','Fixed 4'),('f6','Fixed 6'),('glob','Equal norm'),('old','C20'),('sim','Locked + gate')]:
        t=get(k,HOLDOUT).sum((0,1))
        ax[1].plot(100*t[:,2]/base[...,0].sum(),net(t)/3,'.-',label=label)
        point=chosen[k].sum((0,1))
        ax[2].scatter(point[2]*100/base[...,0].sum(),point[0]/3,s=75,label=label)
    for a in ax[1:]:
        a.axvline(.14,color='0.5',ls='--')
        a.set_xlabel('New false splits (%)')
        a.grid(alpha=.15)
    ax[1].set(xlim=(0,.32),title='Strength sweep',ylabel='New strict pairs minus losses / seed')
    ax[1].legend(fontsize=8)
    ax[2].set(title='Development-selected settings',ylabel='New strict pairs / seed')
    ax[2].margins(x=.18,y=.2)
    out=PROJECT_ROOT/'output/Task4/PI_sLSSIM/audit_carrier'
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'carrier_comparison.png',dpi=145)
    plt.close(fig)
    for k in ('glob','sim','old'):
        print('same scale',k,get(k,HOLDOUT).sum((0,1))[:,[0,1,2,3]].astype(int).tolist())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--appendix',type=Path)
    args=p.parse_args()
    report(args.files,args.appendix)
