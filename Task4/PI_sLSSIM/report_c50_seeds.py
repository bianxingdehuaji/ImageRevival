"""Verify the C50 seed pairs, then bootstrap paired fields (no training)."""
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AR = PROJECT_ROOT / "output/Task4/PI_sLSSIM/archive_records"
D = AR / "c50_classic_aniso"
SEEDS = (42, 123, 2026)
BASE = (173, 195, 197)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(con, slot):
    seed = SEEDS[slot]
    folder = D if not slot else D / f"s{seed}"
    j = read(folder / f"c50_aniso_classic_s{seed}.json")
    rid = j["run_id"]
    assert j["seed"] == seed and len(j["losses"]) == 60
    assert min(j["losses"]) == j["best_loss"] and np.isfinite(j["losses"]).all()
    assert len(set(j["epoch_dc_gt_sha256"])) == 60
    files = sorted((folder / "external").glob("*.json"))
    assert len(files) == 44
    scores = []
    for f in files:
        row = read(f)
        assert f.name == row["file"] + ".json"
        for key, ref in [("classic", "reverse"), ("hifi", "hifi_transfer")]:
            assert row[key][0] == read(AR / "c36" / ref / f.name)["aniso"][slot]
        scores.append([row["classic"], row["hifi"]])
    x = np.array(scores)
    assert x.shape == (44, 2, 2, 2) and np.isfinite(x).all()
    assert np.allclose(x.mean(0), j["external_means"])
    assert np.allclose(np.diff(np.diff(x.mean(0), axis=0), axis=1)[0, 0], j["paired_interaction"])
    val = []
    paths = []
    for run in (BASE[slot], rid):
        path, epochs, loss = con.execute("select ckpt_path,epochs,best_loss from sim_runs where run_id=?", (run,)).fetchone()
        file = PROJECT_ROOT / path
        fingerprint = sha(file)
        ck = torch.load(file, map_location="cpu", weights_only=True)
        assert epochs == 60 and ck["seed"] == seed and ck["initial_sha256"] == j["initial_sha256"]
        assert all(torch.isfinite(t).all() for t in ck["model_state_dict"].values())
        if run == rid:
            assert path == j["ckpt_path"] and fingerprint == j["sha256"]
            assert ck["best_loss"] == j["best_loss"] == loss
            assert ck["losses"] == j["losses"] and ck["runner"] == j["runner"]
        else:
            assert fingerprint == read(AR / "c44_oe_bridge/manifest.json")["models"][str(run)]["sha"]
        paths.append(dict(run=run, path=path, sha256=fingerprint))
        rows = con.execute("""select sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse,
                         model_fwhm_px,gt_fwhm_px from sim_metrics where run_id=?
                         and eval_split='biosr4_val' order by sample_name""", (run,)).fetchall()
        assert len(set(r[0] for r in rows)) == len(rows) == 34
        if run == rid:
            keys = ("file","psnr","ssim","nrmse","rse","model_fwhm_px","gt_fwhm_px")
            assert rows == sorted(tuple(r[k] for k in keys) for r in j["biosr4_val_rows"])
        else:
            names = [r[0] for r in rows]
        assert names == [r[0] for r in rows]
        val.append([r[1:3] for r in rows])
    bio = np.array(val).transpose(1,0,2)
    assert np.isfinite(bio).all()
    meta = dict(seed=seed, weights=paths, initial=j["initial_sha256"], best_epoch=1+int(np.argmin(j["losses"])),
                validation=bio.mean(0).tolist(), external=x.mean(0).tolist(), interaction=j["paired_interaction"])
    return meta, bio, x, (names, [f.name for f in files])


def stats(z):
    # seed x field x metric. Identical field draws for all metrics of each split.
    x = z.mean(0)
    draws = np.random.default_rng(42).integers(len(x), size=(10000,len(x)))
    ci = np.quantile(x[draws].mean(1), [.025,.975], axis=0)
    by_seed = z.mean(1)
    return dict(mean=x.mean(0).tolist(), field_ci=ci.T.tolist(), seeds=by_seed.tolist(),
                seed_sd=by_seed.std(0,ddof=1).tolist(), positive_fields=(x>0).sum(0).tolist())


def main():
    torch.set_num_threads(1)
    assert read(AR / "c34_review/external.json")["runs"][4] == list(BASE)
    db = PROJECT_ROOT / "db/sim_experiments.db"
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as con:
        data = [verify(con,i) for i in range(3)]
    assert all(v[3] == data[0][3] for v in data)
    assert len({v[0]["initial"] for v in data}) == 3
    b = np.stack([v[1] for v in data])
    x = np.stack([v[2] for v in data])
    delta = x[:,:,:,1] - x[:,:,:,0]
    result = dict(pairs=[v[0] for v in data], names=list(data[0][3]), bootstrap_seed=42, draws=10000,
                  bio_order=["PSNR","SSIM"], external_order=["HF15","HF22"],
                  bio_old=stats(b[:,:,0]), bio_new=stats(b[:,:,1]), bio_delta=stats(b[:,:,1]-b[:,:,0]),
                  classic_delta=stats(delta[:,:,0]), hifi_delta=stats(delta[:,:,1]),
                  interaction=stats(delta[:,:,1]-delta[:,:,0]),
                  old_response=stats(x[:,:,1,0]-x[:,:,0,0]), new_response=stats(x[:,:,1,1]-x[:,:,0,1]),
                  external_mean=x.mean((0,1)).tolist())
    out = D / "three_seed_summary.json"
    if out.exists():
        assert read(out) == result
    else:
        out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    for k,v in result.items():
        if isinstance(v,dict) or k == "external_mean":
            print(k,v)


if __name__ == "__main__":
    main()
