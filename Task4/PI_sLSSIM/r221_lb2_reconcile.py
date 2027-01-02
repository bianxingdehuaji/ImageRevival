"""Read-only R221 postprocessor. Rebuild corrected tables without GPU or DB writes."""
import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[2]
A = P / "output/Task4/PI_sLSSIM/archive_records"
V = A / "r221_look_back_II/v1"
OUT = V.parent / "review_01"
inputs = {}


def load(p):
    data = p.read_bytes()
    inputs[p.relative_to(P).as_posix()] = hashlib.sha256(data).hexdigest()
    return json.loads(data.decode("utf-8-sig"))


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(ok, name):
    if not ok:
        raise ValueError(name)


def replay():
    cfg = load(V/'replay_protocol.json')
    limits = dict(cfg['alert_thresholds'])
    limits['psnr'] = limits['psnr_db']
    check(limits['psnr'] == .001 and limits['direct_k_component'] == 1e-9
          and all(limits[k] == .0001 for k in ['hf15','hf22','ssim']), "protocol changed")
    result = {}
    specs = [
        ('lb04_c39_replay', ['mw_no_hf_retrain','single_w050_retrain'], [''], 16),
        ('lb05_c23_val16', ['Full9','DC3'], [''], 16),
        ('lb05_c20_44', ['Aniso','Two'], ['classic','hifi'], 44),
        ('lb05_c41_44', [''], ['original','reverse','compensate'], 44),
        ('lb05_c52_34', ['C50','Aniso'], ['classic','triad','hifi'], 34)]
    for key, models, cond, n in specs:
        data = load(V/(key+'.json'))
        rows = data['rows']
        ix = {(r['field'],r.get('cond',''),r.get('model',r.get('arm','')),r['seed']):r for r in rows}
        names = sorted({r['field'] for r in rows})
        check(len(names)==n and len(ix)==len(rows)==n*3*len(cond)*len(models),key)
        alerts, flips, counters, maximum = [], [], Counter(), {}
        metrics = list(rows[0]['old'])
        for (f,c,m,s),r in ix.items():
            delta = {k:r['replay'][k]-r['old'][k] for k in metrics}
            if 'k_used' in r and c:
                if 'c52' in key:
                    ref = load(A/'c52_cross/fields'/(f+'.json'))['k'][c]
                elif c=='classic':
                    ref = load(A/'c36/reverse'/(f+'.json'))['classic_k']
                else:
                    ref = np.array(load(A/'c36/hifi_transfer'/(f+'.json'))['k'])
                    if c=='compensate':
                        ref = -ref
                delta['direct_k_component'] = float(np.max(np.abs(np.asarray(ref)-r['k_used'])))
            failures = []
            for k,v in delta.items():
                check(math.isfinite(v), (key,f,k))
                maximum[k] = max(maximum.get(k,0),abs(v))
                if abs(v)>limits[k]:
                    counters[k]+=1
                    failures.append(k)
            if failures:
                alerts.append(dict(field=f,model=m,seed=s,run=r['run_id'],condition=c,
                                   failed=failures,diff=delta,old=r['old'],replay=r['replay']))
        summary = {}
        for metric in rows[0]['replay']:
            vals = {}
            for source in (['old','replay'] if metric in metrics else ['replay']):
                x = np.array([[[[ix[f,c,m,s][source][metric] for s in (42,123,2026)]
                                for m in models] for c in cond] for f in names])
                check(np.isfinite(x).all(),metric)
                gap = x[:,:,0]-x[:,:,1] if len(models)==2 else x[:,0:1,0]-x[:,1:,0]
                g = gap.mean(2)
                eff = g[:,0]
                if 'c52' in key:
                    eff = g[:,0]-g[:,1]
                if 'c20' in key:
                    eff = g[:,1]-g[:,0]
                adj = 3 if 'c39' in key and metric in metrics else 1
                sample = np.random.default_rng(42).choice(eff,(10000,n)).mean(1)
                vals[source] = dict(means=x.mean((0,3)).tolist(),gaps=g.mean(0).tolist(),
                    effect=float(eff.mean()),positive=int(sum(eff>0)),
                    interval=np.quantile(sample,[.025/adj,1-.025/adj]).tolist(),
                    confidence=1-.05/adj)
                if source=='old':
                    prev = g
                    prev_seed = gap
                    prev_eff = eff
                elif metric in metrics:
                    for label,before,after in [('field',prev,g),('seed',prev_seed,gap),
                                               ('effect',prev_eff[:,None],eff[:,None])]:
                        for idx in np.argwhere(np.sign(before)!=np.sign(after)):
                            i,l = idx[:2]
                            flips.append(dict(metric=metric,level=label,field=names[i],
                                condition=('effect' if label=='effect' else cond[l if len(models)>1 else l+1]),
                                seed=[42,123,2026][idx[2]] if label=='seed' else None,
                                old=float(before[tuple(idx)]),replay=float(after[tuple(idx)])))
            summary[metric] = vals
        result[key] = dict(rows=len(rows),legacy_count=data['n_alerts'],alert_rows=len(alerts),
                           fields=len({r['field'] for r in alerts}),cells=sum(counters.values()),
                           counts={k:counters[k] for k in maximum},max_abs_diff=maximum,
                           alerts=alerts,sign_changes=flips,stats=summary,
                           code_sha=sorted(set(r['code_sha256'] for r in rows)))
    return result


def optics(db):
    old = load(V/'lb06_optical_metrics.json')
    scores = {}
    for src in old['reused_680_side_table_files']:
        rid = src['run_id']
        p = A/'c50_optics_review'/src['file']
        check(digest(p)==src['sha256'],str(p))
        for r in load(p)['rows']:
            k = rid,r['sample_name']
            check(k not in scores and r['run_id']==rid and math.isfinite(r['squirrel_rse']),k)
            scores[k] = ('sidecar',r['squirrel_rse'],None,r['metric_id'])
    check(len(scores)==680,'sidecar coverage')
    for r in old['wf_rse_replay_rows']:
        k = r['run_id'],r['field']
        check(k not in scores and math.isfinite(r['new_wf_rse_sigma2']),k)
        scores[k] = ('phaseII',r['new_wf_rse_sigma2'],None,None)
    for rid,eid in [(162,177),(163,190),(164,191),(166,176)]:
        z = load(A/'c33'/f'c33_optical_r{rid}.json')
        check((rid,eid)==(z['source_id'],z['run_id']) and 'sigma2' in z['optics'],rid)
        for i in (rid,eid):
            path,cfg = db.execute('select ckpt_path,loss_config from sim_runs where run_id=?',(i,)).fetchone()
            check(Path(path)==Path(z['ckpt_path']) and digest(P/path)==z['sha256'],i)
            if i==eid:
                check(f'source={rid}; optics=WF2_Hann_paired' in cfg,i)
        for r in z['biosr4_val_rows']:
            k = rid,r['file']
            q = db.execute("select squirrel_rse from sim_metrics where run_id=? and sample_name=? and eval_split='biosr4_val'",(eid,k[1])).fetchall()
            check(k not in scores and q==[(r['rse'],)] and math.isfinite(r['rse']),k)
            scores[k] = ('c33_eval_only',r['rse'],eid,None)
    inventory = []
    for rid in [*range(136,150),*range(152,170),173,193,195,197]:
        rows = db.execute("select metric_id,sample_name,squirrel_rse from sim_metrics where run_id=? and eval_split='biosr4_val' order by sample_name",(rid,)).fetchall()
        check(len(rows)==34,rid)
        model = db.execute('select model_name from sim_runs where run_id=?',(rid,)).fetchone()[0]
        for mid,name,sql in rows:
            src,val,eid,linked = scores.pop((rid,name),('unmeasured',None,None,None))
            check(linked in (None,mid) and (sql is None)==(rid<166),mid)
            inventory.append(dict(run=rid,model=model,field=name,metric_id=mid,
                blurred_gt_residual=sql,wf_rse_sigma2=val,origin=src,eval_run=eid))
    check(not scores,'unlinked optical rows')
    missing = sorted(db.execute("select run_id,sample_name from sim_metrics join sim_runs using(run_id) where task_tag='Task4_C38' and model_fwhm_px is null"))
    check(missing==sorted((r['run_id'],r['sample_name']) for r in old['c38_missing_fwhm_rows'] if r['model_fwhm_px'] is None),'C38')
    return dict(counts=dict(Counter(x['origin'] for x in inventory)),rows=inventory,
                c38_null=[dict(run=i,field=f,model_fwhm_px=None) for i,f in missing])

def selection():
    result = []
    for p in sorted((A/'c46_49_pilot/real').glob('*.json')):
        t = load(p)
        if t['split']!='C20':
            continue
        avg = {k:float(np.mean(t['projection'][k])) for k in ['hifi','classic','triad']}
        selected = max(avg,key=avg.get)
        check(selected==t['choice'],p)
        pair = {k:[float(np.mean(np.asarray(t['scores'][k][m])[:,0])) for m in ['Two','Aniso']] for k in avg}
        result.append(dict(field=t['file'],projection=avg,choice=selected,hf15=pair,
                           minus_triad=(np.array(pair[selected])-pair['triad']).tolist()))
    check(len(result)==44,'C49')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true',help='Create missing outputs only')
    args = parser.parse_args()
    path = P/'db/sim_experiments.db'
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
        db.execute('pragma query_only=on')
        check(digest(path)=='1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643','R221 snapshot required')
        data = {'replay':replay(),'optics':optics(db),'selection':selection()}
    print([(k,r['alert_rows'],r['cells'],len(r['sign_changes'])) for k,r in data['replay'].items()])
    print(data['optics']['counts'],Counter(r['choice'] for r in data['selection']))
    if args.build:
        OUT.mkdir(parents=True,exist_ok=True)
    for key,value in data.items():
        p = OUT/(key+'.json')
        if args.build and not p.exists():
            with p.open('x',encoding='utf8') as stream:
                json.dump(value,stream,ensure_ascii=False,allow_nan=False,indent=1)
        check(load(p)==value,p)
    files = [Path(__file__),path,V/'package/requirements_lock.txt',V/'package/inputs_and_licenses.md',
             OUT/'INDEX.md',P/'report/2026-12-29_R221_reconciled_ledger.md']
    for f in files:
        inputs[f.relative_to(P).as_posix()] = digest(f)
    target = OUT/'manifest.json'
    if args.build and not target.exists():
        with target.open('x',encoding='utf8') as stream:
            json.dump(inputs,stream,indent=1,sort_keys=True)
    check(json.loads(target.read_text(encoding='utf8'))==inputs,'manifest mismatch')
    print('Verified',len(inputs),'hashes')


if __name__=='__main__':
    main()

