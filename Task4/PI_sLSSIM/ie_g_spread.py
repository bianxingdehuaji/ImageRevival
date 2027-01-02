"""Exploratory diagnostics. Use ie_g_stats.py's paired scene weights."""
from ie_g_stats import *
for rid in ['173','138']:
    z=np.array([v['runs'][rid]['z'] for v in r]).reshape(192,2,2,-1)
    k=kernel(z)
    print(rid,'negative positive SD rows, near far columns',z[...,1].std(0,ddof=1))
    for m in [3,8]:
        d=k[:,:,:,m]-k[:,:,:,1]
        print(m,stat(d[:,:,0]-d[:,:,1]),stat(d[:,:,0]))
    j=out[rid]['selected']
    v=np.array([a['runs'][rid]['parts'] for a in r]).reshape(192,2,2,-1)[96:,:,:,j]
    pre=z[96:,:,:,2]
    print('held channel gain', (v[:,1]-v[:,0]).mean(0),'sd before after',pre.std(0),(pre-v).std(0))
    print('held deletion interaction',stat(np.diff(kernel(pre)-kernel(pre-v),axis=-1)[:,:,0],V))
