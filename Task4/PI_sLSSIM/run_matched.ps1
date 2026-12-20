param([switch]$BioSR)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:TQDM_DISABLE = '1'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$python = Join-Path $root '.venv\Scripts\python.exe'
$terms = 'l1','grad','fft','hess','sparse','nonneg','fwd','all'
$extra = @()
if ($BioSR) {
    $terms = 'l1','grad','fwd','p1','p2','p3','p4','p5','p6','p7','p8'
    $extra = @('--biosr')
}
foreach ($loss in $terms) {
    $curve = Join-Path $root "output/Task4/PI_sLSSIM/1_PI_sLSSIM_Training/matched_${loss}_s42/training_loss_curve.png"
    $pattern = Join-Path $root "model/Task4/PI_sLSSIM/pi_slssim_matched_${loss}_s42_*.pth"
    if ((Test-Path $curve) -and (Test-Path $pattern)) {
        $done = & $python -c "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); print(c.execute('SELECT count(distinct sample_name) FROM sim_metrics WHERE eval_split=? AND run_id=(SELECT max(run_id) FROM sim_runs WHERE model_name=? AND epochs=60)',('val',sys.argv[2])).fetchone()[0])" (Join-Path $root 'db/sim_experiments.db') "PI-sLSSIM-RCAN (matched_${loss}_s42)"
        if ($done -eq 16) { continue }
    }
    & $python -u "$PSScriptRoot/1_PI_sLSSIM_Training.py" --matched-loss $loss --epochs 60 --seed 42 --max-val-plots 1
    if ($LASTEXITCODE) { throw "Training failed for $loss" }
}
& $python -u "$PSScriptRoot/3_Ablation_And_Stress_Eval.py" --matched-seed 42 --max-plots-per-split 1 @extra
if ($LASTEXITCODE) { throw 'Evaluation failed' }
