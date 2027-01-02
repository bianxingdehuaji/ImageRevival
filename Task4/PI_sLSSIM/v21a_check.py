"""CPU only. Extract four reviewed functions without importing training or GPU modules."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import ast, json, hashlib, types
from pathlib import Path
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter

here=Path(__file__).resolve().parent
root=here.parents[1]
out=root/'output/Task4/PI_sLSSIM/archive_records/v2_1_phase2_p1a'
folder=root/'datasets/Task4/external_biotisr/raw'
sha=lambda b:hashlib.sha256(b).hexdigest()
load=lambda f:json.loads(f.read_text(encoding='utf-8-sig'))
cfg=load(out/'protocol.json')
env={'np':np,'gaussian_filter':gaussian_filter,'c':types.SimpleNamespace()}
sources={}
for file,funcs,digest in [
    ('run_c31_broadnet',['_gentle_equalize_minmax'],'fce66d30f436269a111efec8409da939d475fef42aa5a9929d18d0ede8e90958'),
    ('c38_gpu',['projected','search'],'58f623d0c920fb7335f3971d76111d9e638adcd56a0c8c684beb1d57c2c26542'),
    ('audit_c36_hifi',['disambiguate'],'24c92cccd4758f76760b59ee14bedfaebc54fe42293d1edb7e68e46c7d4c82c2')]:
    b=(here/(file+'.py')).read_bytes()
    assert sha(b)==digest
    sources[file]=digest
    nodes=[x for x in ast.parse(b).body if isinstance(x,ast.FunctionDef) and x.name in funcs]
    exec(compile(ast.Module(nodes,type_ignores=[]),file,'exec'),env)
    env['c']._gentle_equalize_minmax=env['_gentle_equalize_minmax']

def dump(name,data):
    s=json.dumps(data,indent=2,allow_nan=False,default=lambda x:x.tolist())
    path=out/name
    if path.exists():
        assert json.loads(s)==load(path),name
    else:
        with path.open('x',encoding='utf8') as f:f.write(s+'\n')

def diagnostics(dc,ac):
    f=np.fft.fftfreq(502)*502
    rad=np.hypot(f[:,None],f)/1004
    mask=(rad>=.085)&(rad<=.235)
    w=np.hanning(502)
    arr=abs(np.fft.fft2((dc-gaussian_filter(dc,(0.,4.,4.)))*ac*np.outer(w,w)))
    result=[]
    for a in arr:
        i,k=np.unravel_index(np.where(mask,a,0).argmax(),a.shape)
        other=mask&((abs(f[:,None]-f[i])>4.00000001)|(abs(f-f[k])>4.00000001))
        u,v=np.unravel_index(np.where(other,a,0).argmax(),a.shape)
        score=a[i,k]/(np.median(a[mask])+1e-8)
        result.append(dict(first=[f[i],f[k]],second=[f[u],f[v]],ratio=a[i,k]/a[u,v],
                           score=score,fallback=score<4.5))
    return result

def main():
    paths={i:folder/f'Microtubules_Cell_{i:03}_level_02.tif' for i in range(1,56)}
    ids=cfg['cells']
    manifest={}
    for i,p in paths.items():
        x=tifffile.imread(p)
        assert x.shape==(9,502,502) and x.dtype==np.uint16
        manifest[i]=dict(file=p.name,sha=sha(p.read_bytes()),array=sha(x.tobytes()),
                         group='excluded' if i==54 else 'dev' if i in ids else 'test')
    for key in ['sha','array']:
        assert len({t[key] for t in manifest.values()})==54 and manifest[49][key]==manifest[54][key]
    prior=load(out.parent/'c34_review/external.json')['manifest']
    assert {r['cell'] for r in prior}==set(paths)-{54}
    for row in prior:
        t=manifest[row['cell']]
        assert t['file']==row['file'] and t['array']==row['raw_sha'] and (t['group']=='test')==row['c20']
    dump('raw_identity.json',manifest)
    dev=[];h=[]
    for i in ids:
        raw=tifffile.imread(paths[i])
        dc,ac=env['projected'](raw)
        q=env['search'](dc,ac,full=True)*1004
        dev.append(dict(cell=i,q=q,diagnostics=diagnostics(dc,ac)))
        path=out/(paths[i].name+'.json')
        if path.exists():
            rec=load(path)
            assert rec['field']==paths[i].name
            item=dict(cell=i)
            for n,tag in enumerate(['H0','H1']):
                assert abs(rec[tag]['nm']-cfg['nm'][n])<1e-10
                assert abs(rec[tag]['df']-1/(502*cfg['nm'][n]*.001))<1e-14
                assert (np.ptp(rec[tag]['initial_bins'])>8)==bool(rec[tag]['fallback'])
                k,s=env['disambiguate'](raw,rec[tag]['params'])
                assert np.allclose(np.linalg.norm(k,axis=1)*1004,np.array(rec[tag]['params'])[:,1],rtol=0,atol=1e-10)
                item[tag]=dict(q=k*1004,sign_peaks=s,fallback=rec[tag]['fallback'])
            h.append(item)
    q=np.array([t['q'] for t in dev])
    ref=np.array([np.median(np.delete(q,i,axis=0),axis=0) for i in range(len(ids))])
    err=abs(q-ref).max(2)
    hit=err<=4+1e-10
    flip=(q*ref).sum(2)<0
    print('median',np.median(q,0),'coverage',hit.sum(0),'opposed',flip.sum(0))
    print('errors',err.round(2))
    dump('development.json',dict(fields=dev,source=sources,median=np.median(q,0),loo=ref,
         max_error=err,hit=hit,opposed=flip,coverage=hit.sum(0)))
    if len(h)!=10:
        print('H not complete',len(h));return
    old,new=[np.array([t[tag]['q'] for t in h]) for tag in ('H0','H1')]
    delta=abs(old-new).max(2)
    assert np.isfinite(delta).all()
    print('H absolute max coordinate shifts',delta.round(4))
    print('H median/max',np.median(delta),delta.max(),'exact',sum((delta==0).ravel()))
    dump('pitch.json',dict(fields=h,absolute_max_coordinate_shift=delta,
        exact=(old==new).all(2),above_step=delta>.2+1e-10,above_window=delta>4+1e-10))
    # Recheck leave-one-out with scalar medians. Necessary pair counts for ANY common box.
    import statistics, itertools
    counts=[]
    for d in range(3):
        pairs=[t['q'][d].tolist() for t in dev]
        for i,p in enumerate(pairs):
            residual=max(abs(p[k]-statistics.median([t[k] for j,t in enumerate(pairs) if i!=j])) for k in (0,1))
            assert abs(residual-err[i,d])<1e-9
        counts.append(sum(max(abs(p[k]-t[k]) for k in (0,1))<=8+1e-10 for p,t in itertools.combinations(pairs,2)))
    dot=(old*new).sum(2)
    angle=np.degrees(np.arccos(np.clip(abs(dot)/(np.linalg.norm(old,axis=2)*np.linalg.norm(new,axis=2)),0,1)))
    # Descriptive only. No external angle reference, axis permutation or change to the admission rule.
    geometry={}
    for tag,bins in [('H0',old),('H1',new)]:
        theta=np.sort(np.degrees(np.arctan2(bins[:,:,0],bins[:,:,1]))%180,axis=1)
        gaps=np.diff(np.column_stack([theta,theta[:,0]+180]),axis=1)
        peaks=np.array([t[tag]['sign_peaks'] for t in h])
        geometry[tag]=dict(gaps_deg=gaps,max_gap_error_deg=abs(gaps-60).max(1),
             sign_ratio=peaks.max(2)/peaks.min(2))
    dump('checks.json',dict(pair_counts=counts,axis_change_deg=angle,opposed=dot<0,
         descriptive_geometry=geometry,
         radius_change=np.linalg.norm(new,axis=2)-np.linalg.norm(old,axis=2),
         fields_above_step=np.any(delta>.2+1e-10,axis=1),fields_above_window=np.any(delta>4+1e-10,axis=1)))
    src=root/'Task5/external/HIFI-SIM'
    assert sha((src/'HIFI_from_image_stack.m').read_bytes())=='a9660b0baf974b915df0f4a919ecffce8cb75ace20477f09d719e52a2a8f1343'
    files=[src/'HIFI_from_image_stack.m',*sorted((src/'Main_fun').rglob('*.m')),
           root/'Task5/hifi_compat/phase.m',here/'v21a_hifi.m',Path(__file__).resolve(),
           out.parent/'c34_review/external.json',*sorted(out.glob('*.json'))]
    dump('sha256.manifest', {p.relative_to(root).as_posix():sha(p.read_bytes()) for p in files})

if __name__=='__main__':main()
