"""C12: paired Hessian and sparse ablations. L1 is already trained."""
import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from Task4.PI_sLSSIM.run_c11 import complete, run

TERMS = ("l1", "p5", "p7", "p2", "hess", "sparse")

if __name__ == "__main__":
    os.environ.update(PYTHONUTF8="1", TQDM_DISABLE="1")
    for seed in (123, 2026):
        if not complete(seed, "l1"):
            raise RuntimeError(f"Missing L1 reference for {seed}")
        for term in TERMS[1:]:
            if not complete(seed, term):
                run("1_PI_sLSSIM_Training.py", "--matched-loss", term, "--epochs", "60",
                    "--seed", str(seed), "--max-val-plots", "1")
        run("3_Ablation_And_Stress_Eval.py", "--matched-seed", str(seed), "--c12", "--max-plots-per-split", "1")
        if not all(complete(seed, term, 5) for term in TERMS):
            raise RuntimeError(f"Incomplete metrics for seed {seed}")
    print("C12 complete")
