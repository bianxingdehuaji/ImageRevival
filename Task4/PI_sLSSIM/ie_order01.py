"""One-shot paired order screen. No image writes."""
from itertools import combinations, product
from pathlib import Path
import json
import sys
import numpy as np
import ie_r48 as r

PROJECT_ROOT = Path(__file__).resolve().parents[2]
out = r.p.parent/'order01'
cells = range(44, 52)
offsets = list(product(range(-1, 2), repeat=2))


def save(name, obj):
    with (out/(name+'.json')).open('x', encoding='utf8') as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False))


def score(image):
    z = len(image)//502
    assert image.shape == (502*z, 502*z) and z in (1, 2)
    n = 400*z
    w = np.outer(np.hanning(n), np.hanning(n))
    k = np.arange(-n//2, n//2)
    x, y = np.meshgrid(k, k)
    band = (x*x+y*y >= 169) & (x*x+y*y <= 2500)
    phase = np.exp(2j*np.arctan2(y[band], x[band]))
    ans = []
    for dy, dx in offsets:
        a, b = (51+dy)*z, (51+dx)*z
        u = image[a:a+n, b:b+n].astype(float)
        f = np.fft.fftshift(np.fft.fft2(w*(u-(w*u).sum()/w.sum())))
        p = abs(f[band])**2
        assert np.isfinite(p.sum()) and p.sum() > 0
        ans.append(float(abs(p @ phase)/p.sum()))
    return ans


def pairs(ref, data=None):
    rows = []
    for i, j in combinations(cells, 2):
        if ref[i][0][4] < ref[j][0][4]:
            i, j = j, i
        a, b = np.array(ref[i])[:, :, None]
        c, d = np.array(ref[j])[:, None, :]
        h = np.minimum(a-c, b-d)
        e = abs(a-b)+abs(c-d)
        row = dict(i=i, j=j, H=h[4,4], E=e[4,4], gate=(h-e).min())
        if data is not None:
            u, v = np.array(data[i])[:, :, None]
            s, t = np.array(data[j])[:, None, :]
            same = np.minimum(u-s, v-t)
            row['D'] = [q[4,4] for q in (u-s, v-t, u-t, v-s)]
            row['R'] = [np.minimum(same, q)[4,4] for q in (t-u, s-v)]
            row['robust'] = [(np.minimum(same, q)-e).min() for q in (t-u, s-v)]
            row['retention'] = [v0/row['H'] for v0 in row['D'][:2]] if row['gate']>0 else None
        rows.append(row)
    return rows


def events(rows):
    return {(x['i'], x['j'], k) for x in rows if x['gate']>0
            for k, val in enumerate(x['robust']) if val>0}


@r.torch.inference_mode()
def main():
    r.torch.set_num_threads(1)
    r.torch.backends.cudnn.benchmark = True
    meta, raw, refs = r.check()
    assert meta['sha256'] == r.read(r.p/'protocol.json')['sha256']
    out.mkdir(exist_ok=False)
    plan = PROJECT_ROOT/'log/2027-01-02_Task4_IE_order_feasibility.md'
    save('lock', dict(offsets=offsets, parents=[138,141,142], gpu=meta['gpu'],
                      sha256=meta['sha256'], code=r.sha256(Path(__file__).read_bytes()).hexdigest(),
                      plan=r.sha256(plan.read_bytes()).hexdigest()))
    ref = {i:[score(refs[k][i-44]) for k in 'ab'] for i in cells}
    rows = pairs(ref)
    save('reference', dict(scores=ref, pairs=rows))
    print('A', sum(x['gate']>0 for x in rows), flush=True)
    if not any(x['gate']>0 for x in rows):
        return save('stop', 'A')
    wf = {i:[score(raw[i,l].mean(0)) for l in (3,4)] for i in cells}
    save('widefield', dict(scores=wf, pairs=pairs(ref,wf)))
    dest = out/'eval.db'
    r.db.init_sim_db(db_path=dest)
    for rid in (138,141,142):
        net = r.model(rid).eval()
        data = {i:[] for i in cells}
        metrics = []
        for i,l in product(cells, (3,4)):
            x = raw[i,l]
            feat = np.repeat(r.b.sim_demod_generic(x)[None],9,0)
            assert np.isfinite(feat).all()
            pred = r.predict(net,feat)
            assert pred.shape==(1004,1004) and np.isfinite(pred).all()
            data[i].append(score(pred))
            y = r.c.norm_gt_01(refs['a'][i-44])
            ps, ss = r.c.compute_psnr_ssim(pred,y)
            aux = r.optical(pred,y,x)
            metrics.append(dict(name=f'Factin_Cell_{i:03d}_level_{l:02d}.tif',
                ps=float(ps),ss=float(ss),model_nrmse=float(np.sqrt(np.mean((pred-y)**2))/np.ptp(y)),
                model_fwhm_px=aux['model_fwhm_px'],gt_fwhm_px=aux['gt_fwhm_px'],squirrel_rse=aux['rse']))
        rows = pairs(ref,data)
        run = r.db.log_sim_run(f'order01_{rid}',task_tag='Task4',
            loss_config=f'run_type=eval_only;parent={rid};order01=reference_a',
            ckpt_path=r.source(rid)[1].relative_to(PROJECT_ROOT).as_posix(),db_path=dest)
        save(str(rid),dict(scores=data,pairs=rows,metrics=metrics,run=run))
        for m in metrics:
            r.db.log_sim_metric(run,m.pop('name'),m.pop('ps'),m.pop('ss'),
                                eval_split='order01_a',db_path=dest,**m)
        print(rid,events(rows),flush=True)
        if rid==138 and not events(rows):
            return save('stop','B')
    save('stop','C')


if __name__=='__main__' and __debug__ and sys.argv[1:]==['execute']:
    main()
