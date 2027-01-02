"""Supplementary read-only media, weights and C61 audit."""
from r221_used_scores import *
def media():
    z=zipfile.ZipFile(next((P/'report').glob('*final_v2.pptx')))
    rgb=lambda im:hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
    index={}
    for f in [*(A.parent/'presentation_figures').glob('*.png'), A.parent/'c47_interaction_comparison.png',*(A.parent/'r221_experiment_figures').glob('*.png')]:
        boxes={'f1':[(0,80,2926,910),(0,940,2926,1785)],'f3':[(0,995,2782,1810)]}
        with Image.open(f) as im:
            for box in [None]+boxes.get(f.name[:2],[]):
                index[rgb(im.crop(box) if box else im)]=[f.name,box,im.info.get('dpi'),sha(f)]
    out={}
    for i,r in j(D/'slides.json').items():
        for q in r['images']:
            with Image.open(io.BytesIO(z.read(q))) as im:
                h=rgb(im);out[i+' '+q]=[im.size,h,index.get(h)]
                print(i,im.size,(index.get(h) or ['?'])[0])
    save('media',out)
def provenance():
    hist={r['run_id']:r for r in j('plan_c_R221/runs.json')['SIM']['runs']}
    out=[]
    for m,ids in zip(['Full9','Two','Full_MW','MW_no_hf','Aniso','C50'],[[136,152,153],[138,141,142],[199,200,211],[167,192,196],[173,195,197],[219,221,220]]):
        for s,i in zip([42,123,2026],ids):
            h=hist[i];p=db.execute('select ckpt_path from sim_runs where run_id=?',(i,)).fetchone()[0]
            assert sha(P/p)==h['sha256'] and p==h['ckpt_path'] and h['config']['seed']==s
            out.append([m,s,i,p,h['sha256'],h['config'].get('initial_sha256'),h['config'].get('batches_sha256')])
    save('weights18',out)
    for v in j('plan_c_R221/optics_status.json').values():
        if v['sidecar']:assert sha(P/v['source'])==v['sha256']
def stress():
    rr=[rows('plan_c_R221/'+s) for s in ['snr_low','snr_very_low']]
    names=[r['file'] for r in rr[0]]
    assert len(names)==16 and names==[r['file'] for r in rr[1]]
    out={}
    for model in ['Two','Full_MW','MW_no_hf','Aniso','Full9','C50']:
        x=np.array([[r['scores']['original'][model] for r in v] for v in rr])
        x=np.concatenate([x,-10*np.log10(1-x[:,:,:,2:3]**2)],axis=3)
        if model=='Two':base=x
        y=x-base if model!='Two' else x
        z=y[1]-y[0]
        out[model]=dict(absolute=x.mean((1,2)),D=stat(z[:,:,0].mean(1)),mean=z.mean((0,1)),negative=int((z[:,:,0]<0).sum()),by_structure={k:z[[n.startswith(k) for n in names]].mean((0,1)) for k in ['CCPs','Micro']},by_seed=z.mean(0))
    save('stress',out)
def sensitivity():
    src=A/'r221_R/families_full_and_no_s42.csv'
    table=list(csv.DictReader(src.open()))
    out=dict(source=sha(src),threshold=[],loo={},max_diff={})
    for r in table:
        flags=[float(v)<.05 for k,v in r.items() if '_holm_' in k and v]
        if any(flags) and not all(flags):out['threshold'].append([r['family'],r['contrast']])
    for tag in ['full','no_s42']:
        out['loo'][tag]=[[r['family'],r['contrast']] for r in table if float(r[tag+'_loo_min'])<=0<=float(r[tag+'_loo_max'])]
        for group in ['all122','unique117']+sorted(set(r['family'] for r in table)):
            key=tag+'_holm_'+(group if group in ['all122','unique117'] else 'family')
            pairs=[]
            for r in table:
                if not r[key] or (key.endswith('family') and r['family']!=group):continue
                n=int(r['n_fields'])-int(r[tag+'_zeros']);w=int(r[tag+'_wins'])
                p=min(1,2*sum(math.comb(n,i) for i in range(min(w,n-w)+1))/2**n)
                pairs.append((p,r))
            top=0;errors=[]
            for i,(p,r) in enumerate(sorted(pairs,key=lambda t:t[0])):
                top=max(top,min(1,p*(len(pairs)-i)))
                errors.append(abs(top-float(r[key])))
            out['max_diff'][tag+group]=max(errors)
    save('sensitivity',out)
if __name__=='__main__':
    media();provenance();stress();sensitivity()
