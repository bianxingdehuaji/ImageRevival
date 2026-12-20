"""L1 initialization x sampling experiment with locked C11 diagonals."""
from pathlib import Path
import os
import sqlite3
import subprocess
import sys
import torch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DIAG = {42: 17, 123: 94, 2026: 100}


def lookup(db, i, j):
    tag = f"PI-sLSSIM-RCAN (matched_l1_s{i}_d{j})"
    row = db.execute("SELECT run_id FROM sim_runs WHERE model_name=? AND epochs=60 ORDER BY run_id DESC LIMIT 1", (tag,)).fetchone()
    return row[0] if row else None


def check(db, rid):
    path, = db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()
    ck = torch.load(PROJECT_ROOT / path, map_location="cpu", weights_only=True)
    names = db.execute("SELECT sample_name FROM sim_metrics WHERE run_id=? AND eval_split='val' ORDER BY sample_name", (rid,)).fetchall()
    config = {k:v for k,v in ck["training_args"].items() if k not in ("variant_tag","seed","data_seed")}
    if len(names)!=16 or len(set(names))!=16:
        raise ValueError(f"Incomplete val {rid}")
    return ck["initial_sha256"], ck["batches_sha256"], config, names


def main():
    os.environ.update(PYTHONUTF8="1", TQDM_DISABLE="1")
    db = sqlite3.connect(PROJECT_ROOT / "db/sim_experiments.db")
    refs = {i: check(db,rid) for i,rid in DIAG.items()}
    assert all(ref[2:]==refs[42][2:] for ref in refs.values())
    for i,j in [(42,123),(123,42),(2026,42),(42,2026),(123,2026),(2026,123)]:
        rid = lookup(db,i,j)
        if not rid:
            print("Starting",i,j,flush=True)
            subprocess.run([sys.executable,"-u",HERE / "1_PI_sLSSIM_Training.py","--matched-loss","l1",
                            "--seed",str(i),"--data-seed",str(j),"--epochs","60","--max-val-plots","1"],
                           cwd=PROJECT_ROOT,check=True)
            rid = lookup(db,i,j)
        if check(db,rid) != (refs[i][0],refs[j][1],*refs[42][2:]):
            raise ValueError(f"Mismatch for {i},{j} run {rid}")
        print("Verified",i,j,rid,flush=True)


if __name__ == "__main__":
    main()
