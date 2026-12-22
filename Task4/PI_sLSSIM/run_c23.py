"""C23-5: serial, matched training. Stop on mismatched reference or incomplete metrics."""
import os,sqlite3,subprocess,sys,tempfile,time
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
PROJECT_ROOT=HERE.parents[1]
def query(sql,params):
    with sqlite3.connect((PROJECT_ROOT/'db/sim_experiments.db').as_uri()+'?mode=ro',uri=True) as db:
        return db.execute(sql,params).fetchall()
def info(run):
    path=query('select ckpt_path from sim_runs where run_id=?',(run,))[0][0]
    c=torch.load(PROJECT_ROOT/path,map_location='cpu',weights_only=True)
    return c['initial_sha256'],c['batches_sha256'],c['input_mode'],c['training_args']
def lookup(seed):
    return query('select run_id from sim_runs where model_name=? order by run_id desc',
                 (f'PI-sLSSIM-RCAN (c23_dc3_s{seed})',))
if __name__=='__main__':
    os.environ.update(PYTHONUTF8='1',TQDM_DISABLE='1')
    assert torch.cuda.is_available()
    paired=[]
    for seed,ref in [(42,17),(123,94),(2026,100)]:
        a,b,mode,args=info(ref)
        assert a and b and mode=='full9' and args['seed']==seed
        if not lookup(seed):
            print(time.ctime(),'START',seed,ref,flush=True)
            subprocess.run([sys.executable,'-u',HERE/'1_PI_sLSSIM_Training.py','--matched-loss','l1',
                '--epochs','60','--seed',str(seed),'--max-val-plots','1','--c23-dc3'],cwd=PROJECT_ROOT,check=True)
        run=lookup(seed)[0][0]
        i,h,m,c=info(run)
        counts=query("select count(distinct sample_name) from sim_metrics where eval_split='val' and run_id=?",(run,))
        if (a,b,'dc3')!=(i,h,m) or counts!=[(16,)]:
            raise RuntimeError(f'Pair mismatch or incomplete validation: {ref} vs {run}')
        for key,value in args.items():
            if key not in ('variant_tag','input_mode') and c.get(key)!=value:
                raise RuntimeError(f'Config mismatch {key}')
        print('PAIRED',seed,ref,run,i,h,flush=True)
        paired.append((ref,run))
    dest=Path(tempfile.gettempdir())/time.strftime('C23_trained_%Y%m%d_%H%M%S.txt')
    print('EVALUATION',dest,flush=True)
    with dest.open('x',encoding='utf8') as stream:
        for ref,run in paired:
            subprocess.run([sys.executable,'-u',HERE/'audit_phase_c23.py','--runs',str(ref),
                            '--trained-run',str(run)],stdout=stream,cwd=PROJECT_ROOT,check=True)
    subprocess.run([sys.executable,'-u',HERE/'report_phase_c23.py',dest],cwd=PROJECT_ROOT,check=True)
    print('C23-5 complete',flush=True)
