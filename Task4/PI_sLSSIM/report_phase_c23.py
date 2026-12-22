"""C23 field-paired summary; optional evaluation of a completed DC3 queue."""
import argparse,json
from pathlib import Path
import numpy as np
PROJECT_ROOT=Path(__file__).resolve().parents[2]
def report(paths,appendix=None):
    data={}
    for path in paths:
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if line.startswith('FIELD '):
                run,cell,r=json.loads(line[6:])
                assert cell not in data.setdefault(run,{})
                data[run][cell]=r
    cells=sorted(p.stem for p in (PROJECT_ROOT/'datasets/Task4/val/raw').glob('*.tif'))
    assert len(cells)==16 and all(sorted(x)==cells for x in data.values())
    assert set(data) in ({13,17,94,100},{17,94,100})
    mt=[c for c in cells if 'Microtubules' in c]
    def get(runs,k,struct=False):
        return np.array([[data[r][c][k][6:] if struct else data[r][c][k][:6]
                          for c in (mt if struct else cells)] for r in runs],float)
    rng=np.random.default_rng(23)
    draws=rng.integers(16,size=(10000,16))
    for runs in [[13],[17,94,100]]:
        if runs[0] not in data:continue
        print('runs',runs)
        base=get(runs,'full')
        print('base',base.mean((0,1)).round(6),'structure',get(runs,'full',True).sum((0,1)))
        for k in data[runs[0]][cells[0]]:
            if k=='full':continue
            z=get(runs,k)
            d=(z-base).mean(0)
            ci=np.quantile(d[draws,:4].mean(1),[.025,.975],axis=0)
            st=get(runs,k,True).sum((0,1))
            print(k,d.mean(0).round(6),st.astype(int))
            if k in ('dc','trained'):
                print('CI',ci.round(6),'by run',(z-base).mean(1)[:,0].round(6),
                      'CCP',d[:8].mean(0)[:4].round(6),'MT',d[8:].mean(0)[:4].round(6))
    if appendix:
        with appendix.open('x',encoding='utf8') as f:
            print('# C23 · BioSR 逐视野指标',file=f)
            print('\n[主报告](2026-12-22_Task4_C23.md)。绝对指标。频带为 0.15–0.25 周期/输出像素。微管依次为命中、新增、损失、误拆、参考峰对、单峰和新增误拆。\n',file=f)
            print('|Run|视野|输入|PSNR|SSIM|频带相对误差|频带相关|输出改动 MAE|输入越界率|微管计数|',file=f)
            print('|'+'---|'*10,file=f)
            for r in sorted(data):
                for c in cells:
                    for k,v in data[r][c].items():
                        print('|'+str(r)+'|'+c+'|'+k+'|'+'|'.join(f'{x:.7f}' for x in v[:6])+'|'+'/'.join(map(str,v[6:]))+'|',file=f)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--appendix',type=Path)
    args=p.parse_args()
    report(args.files,args.appendix)
