"""Exact projection decomposition in the original network channel basis."""
from pathlib import Path
import sys,json,numpy as np
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/contextfreq01'
rows=[r for b in range(4) for r in json.loads((p/f'b{b}.json').read_text())]
result={}
for k in [-1,3,4,5]:
    a=[r for r in rows if r['col']==k]
    w=np.array([[s['signed'] for s in r['runs'].values()] for r in a])
    z=np.array([[s['layers'] for s in r['runs'].values()] for r in a])
    assert w.shape==(12,3,2,7)
    def decompose(ww,zz):
        g=np.abs(ww[...,2]).mean((0,1))
        u=ww[...,5].mean((0,1))
        c=g/u
        assert np.allclose(g[1]/g[0],u[1]/u[0]*c[1]/c[0])
        means=zz[...,0].mean((0,1))
        ratio=means[1]/means[0]
        return dict(g=g.tolist(),unsigned=u.tolist(),retention=c.tolist(),factor=[float(u[1]/u[0]),float(c[1]/c[0])],
                    ratios=ratio.tolist(),late=float(ratio[11]/ratio[10]))
    summary=decompose(w,z)
    summary['seeds']=[decompose(w[:,i:i+1],z[:,i:i+1]) for i in range(3)]
    g=np.abs(w[...,2]).mean(1)
    c=g/w[...,5].mean(1)
    summary['c_lower']=int(sum(c[:,1]<c[:,0]))
    summary['g_lower_by_seed']=(abs(w[:,:,1,2])<abs(w[:,:,0,2])).sum(0).tolist()
    result[str(k)]=summary
    print(k,'retention',np.round(summary['retention'],4),'factors',np.round(summary['factor'],4),
          'lower',summary['c_lower'],summary['g_lower_by_seed'],'late',np.round([s['late'] for s in summary['seeds']],3))
f=p/'last.json'
if f.exists():
    assert result==json.loads(f.read_text())
elif '--archive' in sys.argv:
    with f.open('x') as h:
        json.dump(result,h,allow_nan=False)
