"""Paired C11 repeat runs, reusing seed 42 as reference."""
from pathlib import Path
import os
import sqlite3
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
TERMS = ("l1", "c7noise", "c10block", "c10shuffle", "c8half", "c8double")


def complete(seed, term, splits=1):
    with sqlite3.connect(PROJECT_ROOT / "db/sim_experiments.db") as db:
        row = db.execute("SELECT run_id,ckpt_path FROM sim_runs WHERE model_name=? AND epochs=60 ORDER BY run_id DESC LIMIT 1",
                         (f"PI-sLSSIM-RCAN (matched_{term}_s{seed})",)).fetchone()
        if not row or not (PROJECT_ROOT / row[1]).is_file():
            return False
        counts = dict(db.execute("SELECT eval_split,count(distinct sample_name) FROM sim_metrics WHERE run_id=? GROUP BY eval_split", (row[0],)))
        return counts.get("val") == 16 and sum(n == 16 for n in counts.values()) >= splits


def run(script, *args):
    print(time.ctime(), script, *args, flush=True)
    subprocess.run([sys.executable, "-u", HERE / script, *args], cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    os.environ.update(PYTHONUTF8="1", TQDM_DISABLE="1")
    for seed in (123, 2026):
        for term in TERMS:
            if not complete(seed, term):
                run("1_PI_sLSSIM_Training.py", "--matched-loss", term, "--epochs", "60",
                    "--seed", str(seed), "--max-val-plots", "1")
        run("3_Ablation_And_Stress_Eval.py", "--matched-seed", str(seed), "--c11", "--max-plots-per-split", "1")
        if not all(complete(seed, term, 5) for term in TERMS):
            raise RuntimeError(f"Incomplete metrics for seed {seed}")
    print("C11 complete")
