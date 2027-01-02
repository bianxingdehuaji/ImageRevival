"""Check stress provenance by regenerating in memory only; test split identities."""
from audit_plan_c59 import D,DATA,PROJECT_ROOT,save,json,np,collections,tifffile
import sys
sys.path.insert(0,str(PROJECT_ROOT))
from Task4 import prepare_task4_dataset as t


def main():
    ids=json.loads((D/"identities.json").read_text())
    info={}
    for s,rows in ids.items():
        info[s]={k:len(set(v[k] for v in rows.values())) for k in ("raw","gt","cell")}
    overlap={}
    for tr in ("train","biosr4/train"):
        for test in ("val","biosr4/val","external_biotisr","external_c38"):
            keys=["raw","gt"] if test.startswith("external") else ["cell","raw","gt"]
            overlap[tr+" vs "+test]={k:sorted({v[k] for v in ids[tr].values()} & {v[k] for v in ids[test].values()}) for k in keys}
    dup={}
    for s,rows in ids.items():
        d=collections.defaultdict(list)
        for name,r in rows.items():
            d[r['raw']].append(name)
        dup[s]=[g for g in d.values() if len(g)>1]
    print(info,overlap,dup,flush=True)
    replay={}
    for i,split in enumerate(("snr_low","snr_very_low","mie_scattering","zernike_aberration")):
        key="val_stress/"+split
        assert set(ids[key])==set(ids["val"])
        replay[split]={}
        for j,name in enumerate(sorted(ids[key])):
            assert ids["val"][name]==ids["biosr4/val"][name]
            assert ids[key][name]["gt"]==ids["val"][name]["gt"]
            raw=t._normalize_stack_01(tifffile.imread(DATA/"val/raw"/name))
            rng=np.random.default_rng(2026+1000*i+j)
            if i<2:
                y=t.synthesize_low_snr_stack(raw,photon_budget=[120.,45.][i],read_noise_std=[.025,.05][i],
                                             haze_amp=[.04,.08][i],rng=rng)
            elif i==2:
                y=t.synthesize_mie_scattering_stack(raw,rng=rng)
            else:
                y=t.synthesize_zernike_aberration_stack(raw,rng=rng,rms_min_waves=.15,rms_max_waves=.22)
            err=abs(t._to_uint16(y).astype(float)-tifffile.imread(DATA/key/"raw"/name))
            replay[split][name]=[float(err.max()),float(err.mean())]
        print(split,np.max(list(replay[split].values()),axis=0),flush=True)
    save("splits",dict(counts=info,overlap=overlap,duplicates=dup,regeneration_max_mean=replay))


if __name__=="__main__":
    main()
