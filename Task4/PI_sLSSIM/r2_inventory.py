"""R2 preflight. Standard-library only. No experiment imports, no updates."""
from pathlib import Path
import json, hashlib, collections, math, sqlite3
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'output/Task4/PI_sLSSIM/archive_records'
DATA=ROOT/'datasets/Task4/biosr4'
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def rows(d,pat='*.json'):return [read(f) for f in sorted((P/d).glob(pat))]
def shape(x,*dims):
    if not dims:return isinstance(x,(int,float)) and math.isfinite(x)
    return isinstance(x,list) and len(x)==dims[0] and all(shape(q,*dims[1:]) for q in x)
def audit():
    result={}
    db=sqlite3.connect((ROOT/'db/sim_experiments.db').as_uri()+'?mode=ro',uri=True)
    result['runs_max']=db.execute('select count(*),max(run_id) from sim_runs').fetchone()
    pairs=read(P/'c50_classic_aniso/three_seed_summary.json')['pairs']
    meta=read(P/'c52_cross/summary.json')
    assert [a['seed'] for a in pairs]==meta['seeds']==[42,123,2026]
    assert meta['runs']==[[173,195,197],[219,221,220]]
    result['weights']={}
    for j,a in enumerate(pairs):
        for i,w in enumerate(a['weights']):
            rid=w['run']
            assert rid==meta['runs'][i][j]
            ck=db.execute('select ckpt_path from sim_runs where run_id=?',(rid,)).fetchone()[0]
            assert (ROOT/ck).resolve()==(ROOT/w['path']).resolve() and sha(ROOT/ck)==w['sha256']
            result['weights'][rid]=[a['seed'],w['sha256']]
    assert len(result['weights'])==6
    db.close()
    t=rows('c50_classic_aniso/cache')
    cells=collections.defaultdict(set)
    for a in t:
        name=a['file']
        cell,level=name.split('_level_')
        cells[cell].add(level)
        assert shape(a['k'],3,2)
        assert sha(DATA/'train/raw'/name)==a['raw']
    result['C50']={'records':len(t),'raw_unique':len({a['raw'] for a in t}),'levels':dict(collections.Counter(','.join(sorted(v)) for v in cells.values())),'npy_counts':{f.name:sum(1 for _ in f.rglob('*.npy')) for f in P.parent.glob('_*cache*')}}
    v=rows('c52_cross/fields')
    assert len(v)==34
    modes=['classic','triad','hifi']
    for a in v:
        name=a['file']
        assert sha(P/'c52_cross/fields'/(name+'.json'))==meta['fields'][name+'.json']
        assert all(sha(DATA/'val'/q/name)==a[q] for q in ['raw','gt'])
        assert all(shape(a['k'][m],3,2) and shape(a['scores'][m],2,3,4) for m in modes)
    result['C52']={'raw_unique':len({a['raw'] for a in v}),'gt_unique':len({a['gt'] for a in v}),'vector_groups':len(v)*3,'scores4':len(v)*18,'train_raw_overlap':len({a['raw'] for a in v}&{a['raw'] for a in t}),'pairs_with_equal_k':sum(a['k'][m]==a['k'][n] for a in v for j,m in enumerate(modes) for n in modes[:j])}
    def gap(a,m,j):return a['scores'][m][1][j][0]-a['scores'][m][0][j][0]
    result['C52']['historical_classic_minus_triad_gap_db_by_seed']=[sum(gap(a,'classic',j)-gap(a,'triad',j) for a in v)/len(v) for j in range(3)]
    result['C52']['third_axis_ky_negative']={m:sum(a['k'][m][2][0]<0 for a in v) for m in modes}
    result['C52']['third_axis_classic_triad_dot_negative']=sum(sum(x*y for x,y in zip(a['k']['classic'][2],a['k']['triad'][2]))<0 for a in v)
    g=rows('c33','grating_match1_blind1_rep*.json')
    result['C33']=[len(g),len({a['pair'] for b in g for a in b['rows']}),len({a['noise_seed'] for b in g for a in b['rows']})]
    c=rows('c40/pairs')
    assert all(shape(a['truth'],3,2) and all(shape(b['errors'],2,3) for b in a['rows']) for a in c)
    result['C40']=[len(c),sum(len(a['rows']) for a in c),len({str(a['truth']) for a in c})]
    for d in ['c46_49_pilot/simulation','c54_response/fields','plan_c_R221/response']:
        z=rows(d)
        result[d]=[len(z),sum(len(a['rows']) for a in z),list(z[0]['rows'][0])]
        if d=='c54_response/fields':
            assert all(a['runs']['Aniso']==meta['runs'][0] and a['runs']['C50']==meta['runs'][1] for a in z)
            result['C54_keys']=dict(collections.Counter(str((a['photons'],a['mod'])) for a in z))
    r=rows('c46_49_pilot/real')
    result['C47']=dict(collections.Counter(a['split'] for a in r))
    assert all(all(shape(a['k'][m],3,2) for m in modes) for a in r)
    result['C52_C47_name_overlap']=len({a['file'] for a in r}&{a['file'] for a in v})
    result['C52_C47_same_name_and_k']=sum(a['file']==b['file'] and a['k']==b['k'] for a in v for b in r)
    result['script_sha256']=sha(Path(__file__))
    return result
if __name__=='__main__': print(json.dumps(audit(),indent=2))

