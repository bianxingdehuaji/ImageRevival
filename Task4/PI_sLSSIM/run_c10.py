"""Run C10-1/2 and refresh the C10 report."""
import os
from run_c89 import complete, run

if __name__ == "__main__":
    os.environ.update(PYTHONUTF8="1", TQDM_DISABLE="1")
    for term in ("c10block", "c10shuffle"):
        if not complete(term):
            run("1_PI_sLSSIM_Training.py", "--matched-loss", term, "--epochs", "60",
                "--seed", "42", "--max-val-plots", "1")
    run("3_Ablation_And_Stress_Eval.py", "--matched-seed", "42", "--c10", "--max-plots-per-split", "1")
    run("audit_c10.py")
