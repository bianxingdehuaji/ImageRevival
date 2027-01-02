"""Read-only Phase 0-R. No network, image generation, fitting or resampling."""
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
import json
import sqlite3
import struct
import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
base = PROJECT_ROOT/'datasets/Task4'
arc = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records'
read = lambda f: json.loads(f.read_bytes())
digest = lambda a: sha256(a.tobytes()).hexdigest()


def mrc(f):
    with f.open('rb') as stream:
        h = stream.read(1024)
        x,y,z,mode = struct.unpack_from('<4i',h)
        assert mode==6, f
        stream.seek(struct.unpack_from('<i',h,92)[0],1)
        return np.fromfile(stream,dtype='<u2').reshape(z,y,x).squeeze()


def reference(a):
    if a.max()>10000:
        return a
    b = a.astype('f')
    return np.round(b/b.max()*65535).astype('uint16') if b.max() else a


def pairs():
    for tissue,n,l,hold in [('ER',68,6,58),('F-actin',51,12,43),('F-actin_Nonlinear',51,9,51)]:
        root = base/'BioSR_All'/tissue
        counts = Counter()
        stat = defaultdict(list)
        ids = defaultdict(set)
        for i in range(1,n+1):
            d = root/f'Cell_{i:03d}'
            raw,bright,gt,means = [],[],[],[]
            if tissue!='ER':
                bright.append(digest(mrc(d/'RawSIMData_gt.mrc')))
                gt.extend(digest(mrc(f)) for f in sorted(d.glob('SIM_gt*.mrc')))
            for j in range(1,l+1):
                suffix = f'level_{j:02d}'
                if tissue=='ER':
                    bright.append(digest(mrc(d/'RawGTSIMData'/f'RawGTSIMData_{suffix}.mrc')))
                    y = mrc(d/'GTSIM'/f'GTSIM_{suffix}.mrc')
                    gt.append(digest(y))
                z = mrc((d/'RawSIMData' if tissue=='ER' else d)/f'RawSIMData_{suffix}.mrc')
                raw.append(digest(z))
                means.append(float(z.mean()))
                stat[j].append(means[-1])
                if tissue=='F-actin_Nonlinear':
                    continue
                split = 'train' if i<=hold else 'val'
                if j not in (([2,4,6] if tissue=='ER' else [2,5,8]) if i<=hold else [4]):
                    continue
                file = f"{tissue.replace('-','')}_Cell_{i:03d}_{suffix}.tif"
                folder = base/'biosr4'/split
                if tissue!='ER':
                    y = mrc(d/'SIM_gt.mrc')
                counts['pairs']+=1
                counts['raw_match']+=int(np.array_equal(z,tifffile.imread(folder/'raw'/file)))
                counts['gt_match']+=int(np.array_equal(reference(y),tifffile.imread(folder/'gt'/file)))
            counts['ascending']+=int(all(a<b for a,b in zip(means,means[1:])))
            counts['hold_ascending']+=int(i>hold and np.all(np.diff(means)>0))
            counts['same_raw_bright']+=len(set(raw)&set(bright))
            for k,v in zip(['raw','bright','gt'],[raw,bright,gt]):
                counts[k+str(len(set(v)))]+=1
                for h in v:
                    ids[k,h].add(i)
        print(tissue,dict(counts),'cross-cell duplicates',sum(len(v)>1 for v in ids.values()))
        print('median raw DN',np.round([np.median(x) for x in stat.values()],2))
    for split in ('train','biosr4/train','val','biosr4/val'):
        groups = defaultdict(set)
        for f in (base/split/'gt').glob('*.tif'):
            groups[f.stem.split('_level')[0]].add(digest(tifffile.imread(f)))
        print(split,Counter((k.split('_')[0],len(v)) for k,v in groups.items()))


def coverage():
    db = sqlite3.connect((PROJECT_ROOT/'db/sim_experiments.db').as_uri()+'?mode=ro',uri=True)
    print('split, runs, keys, rows, psnr, ssim, nrmse, rse, paired widths')
    for v in db.execute('''select eval_split,count(distinct run_id),count(distinct sample_name),count(*),
            count(model_psnr),count(model_ssim),count(model_nrmse),count(squirrel_rse),
            count(model_fwhm_px+gt_fwhm_px) from sim_metrics group by 1 order by 4 desc'''):
        print(*v)
    db.close()


def stacks():
    for tissue in ['ER','F-actin','F-actin_Nonlinear']:
        d = base/'BioSR_All'/tissue
        files = sorted(d.glob('GT_all*.mrc'))
        volumes = [mrc(f) for f in files]
        print(tissue,'GT_all',[(f.name,v.shape) for f,v in zip(files,volumes)])
        paths = sorted(f.relative_to(d/'Cell_001') for f in (d/'Cell_001').rglob('*.mrc')
                       if f.name.startswith(('GTSIM','SIM_gt')))
        for name in paths:
            hashes = []
            for i in range(len(volumes[0])):
                plane = mrc(d/f'Cell_{i+1:03d}'/name)
                if plane.shape!=volumes[0][i].shape:
                    print('dimension mismatch',tissue,i+1,name,plane.shape,volumes[0][i].shape)
                hashes.append(digest(plane))
            print(name.name,'equal plane counts',
                  [sum(digest(x)==h for x,h in zip(v,hashes)) for v in volumes])
        if len(volumes)==2:
            a,b = volumes
            print('A=B',sum(np.array_equal(x,y) for x,y in zip(a,b)))
            # Descriptive index check only, never reorder or align the images.
            reduced = [v.reshape(len(v),251,v.shape[1]//251,251,v.shape[2]//251).mean((2,4))
                       for v in volumes]
            corr = np.corrcoef(np.concatenate(reduced).reshape(2*len(a),-1))[:len(a),len(a):]
            print('mutual top same index',sum((corr.argmax(0)==np.arange(len(a))) &
                                              (corr.argmax(1)==np.arange(len(a)))),
                  'diagonal min/median/max',np.quantile(corr.diagonal(),[0,.5,1]))
    for side in ['raw','gt']:
        paths = sorted((base/'biosr4/val'/side).glob('*.tif'))
        for folder in ['train','biosr4/train']:
            seen = {digest(tifffile.imread(f)) for f in (base/folder/side).glob('*.tif')}
            print('biosr4/val vs',folder,side,sum(digest(tifffile.imread(f)) in seen for f in paths))


def check_linear_ids():
    """Block means only. No alignment, optical inference, or image export."""
    d = base/'BioSR_All/F-actin'
    a = mrc(d/'GT_all_a.mrc')[43:]
    r = a.reshape(8,251,4,251,4).mean((2,4)).reshape(8,-1)
    for level in range(1,13):
        raw = [mrc(d/f'Cell_{i:03d}'/f'RawSIMData_level_{level:02d}.mrc') for i in range(44,52)]
        x = np.array(raw).reshape(8,9,251,2,251,2).mean((1,3,5)).reshape(8,-1)
        c = np.corrcoef(np.vstack([x,r]))[:8,8:]
        print('ID check',level,int((c.argmax(1)==np.arange(8)).sum()),
              np.round(np.quantile(c.diagonal(),[0,.5,1]),4))


def archived():
    d = arc/'plan_c_R221'
    m = read(d/'matrix.json')
    print(m['groups'],m['metrics'])
    gt = {}
    for split,meta in m['splits'].items():
        rows = [read(d/split/(f+'.json')) for f in m['names']]
        assert [r['file'] for r in rows]==m['names']
        if split=='val':
            gt = {r['file']:r['gt'] for r in rows}
        a = np.array([[r['scores']['original'][k] for k in m['groups']] for r in rows])
        assert a.shape==(16,6,3,6) and np.isfinite(a).all()
        seeds = a
        a = seeds.mean(2)
        np.testing.assert_allclose(a.mean(0),meta['means'],atol=1e-6)
        avg = a.mean(0)
        u,v = avg[:,0].argmax(),avg[:,4].argmax()
        print('whole set winners',m['groups'][u],m['groups'][v],
              'PSNR and HF22 gaps',avg[u,0]-avg[v,0],avg[v,4]-avg[u,4])
        assert all(((a[:,:,k]==a[:,:,k].max(1,keepdims=True)).sum(1)==1).all() for k in [0,4])
        i,j = a[:,:,0].argmax(1),a[:,:,4].argmax(1)
        q = np.arange(len(i))
        print(split,'GT match',sum(gt[r['file']]==r['gt'] for r in rows),
              'different winners',sum(i!=j),'mean HF22 gap',round((a[q,j,4]-a[q,i,4]).mean(),6),
              'mean PSNR gap',round((a[q,i,0]-a[q,j,0]).mean(),6))
        held = []
        for k in range(3):
            other = np.delete(seeds,k,axis=2).mean(2)
            u,v = other[:,:,0].argmax(1),other[:,:,4].argmax(1)
            held.append([np.mean(seeds[q,v,k,4]-seeds[q,u,k,4]),
                         np.mean(seeds[q,u,k,0]-seeds[q,v,k,0])])
        print('held seed diagnostic HF22,PSNR',np.round(held,5).tolist())
    for tissue in ['CCPs','Lysosomes']:
        rows = [read(f)['scores'] for f in sorted((arc/'c38/external').glob(tissue+'*.json'))]
        assert len(rows)==12
        def gap(r,key):
            return np.mean([r[str(i)][key] for i in (173,195,197)])-np.mean([r[str(i)][key] for i in (138,141,142)])
        g = np.array([[gap(r,k) for k in ['hf','hf_signed']] for r in rows])
        print(tissue,g.mean(0),sum(g[:,0]*g[:,1]<0))


if __name__=='__main__' and __debug__:
    coverage()
    archived()
    check_linear_ids()
    stacks()
    pairs()
