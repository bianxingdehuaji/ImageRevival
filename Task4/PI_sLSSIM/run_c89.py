from pathlib import Path
import os
import sqlite3
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DB = PROJECT_ROOT / "db/sim_experiments.db"
TERMS = ("c8norm", "c9huber", "c8uniform", "c8shuffle", "c8half", "c8double", "c9cauchy")


def run(script, *args):
    subprocess.run([sys.executable, "-u", HERE / script, *args], cwd=PROJECT_ROOT, check=True)


def complete(term):
    with sqlite3.connect(DB) as db:
        row = db.execute("""SELECT ckpt_path, count(distinct sample_name) FROM sim_runs
            JOIN sim_metrics USING(run_id) WHERE model_name=? AND epochs=60 AND eval_split='val'
            GROUP BY run_id ORDER BY run_id DESC LIMIT 1""",
            (f"PI-sLSSIM-RCAN (matched_{term}_s42)",)).fetchone()
    return row and row[1] == 16 and (PROJECT_ROOT / row[0]).is_file()


if __name__ == "__main__":
    os.environ.update(PYTHONUTF8="1", TQDM_DISABLE="1")
    for term in TERMS:
        if complete(term):
            continue
        print(time.ctime(), term, flush=True)
        run("1_PI_sLSSIM_Training.py", "--matched-loss", term, "--epochs", "60",
            "--seed", "42", "--max-val-plots", "1")
        try:
            run("report_c89.py")
        except subprocess.CalledProcessError as exc:
            print("Interim report failed", exc, flush=True)
    run("3_Ablation_And_Stress_Eval.py", "--matched-seed", "42", "--c89", "--max-plots-per-split", "1")
    run("report_c89.py", "--final")

