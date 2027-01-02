"""ImageRevival v2.3 Phase II — Main Runner for Dev Stream 22201 ONLY (Staged Circuit-Breaker Execution).

Authoritative spec: `exam/prompt/builder/V23_P2_DEV_REVIEWED_121.md` & `V23_P2_DEV_BUILDER_PROMPT.md`.

Circuit-Breaker Sequence & Hard Budget (<= 3,888 model forward calls, ZERO training, ZERO DB writes, ZERO 22202):
  - Step 0 (0 forwards):
      * Read-only integrity verification of DBs (`sim_experiments.db`, `experiments.db`),
        `v2_3_builder_b/sha256_manifest.json` (13 files), `v2_3_reviewer_121/review_sha.json` (7 files),
        6 frozen weights (`Two: 138/141/142`, `Aniso: 173/195/197`), and prompt SHA-256.
      * CSV column-width check on `v2_3_reviewer_121/` CSVs.
      * Actual condition-expansion signed-angle verification (`< 1e-12 rad`) across all primary_d,
        all 35 conditions, and all 3 axes + INT-11/12 axes (0,1) + INT-14 conjugate + 15/16/17 vs 02/05
        + positive & negative sign-inversion static negative controls.
      * Generate 18 broadband configs of Dev Stream `22201` in memory & pre-extract locked L1/L2/L3/B2/B3
        features BEFORE running any neural network forward pass (verifies zero-energy stop rule too).
  - Step 1A/1B (108 native + 108 hook = 216 forwards):
      * Native INT-00 (`audit_c36_carrier.transferred(raw, k_ref)` for Two; `compute_aniso_diff_wiener_9ch(raw, known_carriers_cyc_hr=k_ref)` for Aniso)
        vs independent Hook INT-00: verify float32 output image & HF15 `max_abs_diff < 1e-5`.
      * Broadband Gate-0 check on INT-00: verify the SAME `>= 17/18` configs achieve 3-seed mean `HF15 > 0.50`
        for BOTH Two-stage and Aniso. HALT immediately if failed!
  - Step 1C (108 forwards; cumulative = 324):
      * `INT-14` (`phase_order=(0,2,1), -k_ref`) algebraic compensation gate vs `INT-00`:
        - Algebra layer (float64 normalized AC complex conjugate max abs diff) `< 1e-12`
        - Feature layer (9-ch HR float32 input max abs diff) `< 1e-5`
        - Network output layer (HR float32 output max abs diff across all 6 weights) `< 1e-4`
        HALT immediately if any layer fails!
  - Step 2 (3,456 forwards for remaining 33 conditions; cumulative = 3,780 + 108 native = 3,888):
      * Reuses cached `INT-00` and `INT-14` results from Step 1 (0 duplicate calls!).
      * Evaluates `INT-17a/b` first among remaining conditions to verify Two-stage invariance vs `INT-15a/b` (`< 1e-6`),
        halting immediately if violated.
      * Completes 18 x 35 x 6 matrix, logging `k_actual, phi_actual, w_orient_actual, coh_actual` and scores.
  - Step 3 (0 forwards, CPU):
      * Fits standardized Ridge (`alpha=1.0`), verifies standardized rank & `VIF < 10`, locks predictors,
        `q99` OOD thresholds, `delta_2 / delta_3`, and writes archives + SHA-256 manifest.
"""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thr_var, "1")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM.audit_c36_carrier import transferred as native_two_transferred
from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN
from Task4.PI_sLSSIM.run_c27_biosr4 import make_psf_channel
from Task4.PI_sLSSIM.run_c32_suite import compute_aniso_diff_wiener_9ch as native_aniso_9ch

from Task4.PI_sLSSIM.v23b_phase2_core import (
    ALLOWED_DEV_STREAM,
    BUILDER_B_P1_DIR,
    PHASE2_DEV_DIR,
    REVIEWER_121_DIR,
    ExpandedCondition,
    HookFrontendResult,
    SyntheticConfigSample,
    compute_hf_band_corr,
    expand_condition_actual,
    extract_predictor_features_for_row,
    generate_dev_stream_22201,
    get_k_ref_cyc_hr,
    hooked_aniso_frontend,
    hooked_two_stage_frontend,
    load_frozen_generator_config,
    load_reviewer_121_csvs,
    precompute_raw_sample_observables,
    sha256_file,
    verify_signed_rotation_and_expansion_gate,
)
from Task4.PI_sLSSIM.v23b_phase2_predictors import (
    compute_dev_family_m_diagnostics,
    fit_and_lock_dev_predictors,
)

SIM_DB_EXPECTED_SHA = "1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643"
EXP_DB_EXPECTED_SHA = "d0e7fec24ef81627486123cd343c7d21e65d31b6adc19ffd0c8db25f95b0764a"
P1_MANIFEST_EXPECTED_SHA = "8c61509e20be3cc2bb99683e9e973dcfa57353471ded2a0c99297f58cac7877a"

WEIGHT_SPECS = (
    ("Two", 138, 42),
    ("Two", 141, 123),
    ("Two", 142, 2026),
    ("Aniso", 173, 42),
    ("Aniso", 195, 123),
    ("Aniso", 197, 2026),
)

MAX_BUDGET_FORWARDS = 3888


class GateFailureHalt(RuntimeError):
    """Raised when any mandatory circuit-breaker gate fails."""


class ModelCallBudgetLedger:
    """Strict non-bypassable forward call counter enforcing <= 3,888 single-config forward evaluations."""

    def __init__(self, max_calls: int = MAX_BUDGET_FORWARDS):
        self.max_calls = int(max_calls)
        self.total_forward_fovs = 0
        self.total_torch_batch_invocations = 0
        self.cache_hits = 0
        self.by_stage: dict[str, int] = {
            "step1a_native_int00": 0,
            "step1b_hook_int00": 0,
            "step1c_hook_int14": 0,
            "step2_remaining_matrix": 0,
        }

    def record_forward(self, stage: str, n_fovs: int = 1) -> None:
        if self.total_forward_fovs + n_fovs > self.max_calls:
            raise GateFailureHalt(
                f"BUDGET EXCEEDED: attempted {self.total_forward_fovs + n_fovs} > cap {self.max_calls}"
            )
        self.total_forward_fovs += int(n_fovs)
        self.total_torch_batch_invocations += 1
        self.by_stage[stage] = self.by_stage.get(stage, 0) + int(n_fovs)


def verify_environment_and_frozen_assets() -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Step 0A: Verify DB hashes, manifests, prompt hashes, errata file presence, and 6 frozen weights."""
    sim_db_p = PROJECT_ROOT / "db" / "sim_experiments.db"
    exp_db_p = PROJECT_ROOT / "db" / "experiments.db"
    sim_sha = sha256_file(sim_db_p)
    exp_sha = sha256_file(exp_db_p)
    if sim_sha != SIM_DB_EXPECTED_SHA:
        raise GateFailureHalt(f"sim_experiments.db SHA mismatch: {sim_sha}")
    if exp_sha != EXP_DB_EXPECTED_SHA:
        raise GateFailureHalt(f"experiments.db SHA mismatch: {exp_sha}")

    # Verify Phase I 13-file manifest
    p1_man_p = BUILDER_B_P1_DIR / "sha256_manifest.json"
    p1_man_sha = sha256_file(p1_man_p)
    if p1_man_sha != P1_MANIFEST_EXPECTED_SHA:
        raise GateFailureHalt(f"Phase I sha256_manifest.json hash mismatch: {p1_man_sha}")
    p1_man = json.loads(p1_man_p.read_text(encoding="utf-8"))
    if len(p1_man) != 13:
        raise GateFailureHalt(f"Expected 13 files in Phase I manifest, got {len(p1_man)}")
    for rel, exp_h in p1_man.items():
        if sha256_file(PROJECT_ROOT / rel) != exp_h:
            raise GateFailureHalt(f"Phase I sealed file modified: {rel}")

    # Verify Reviewer v1.2.1 7-file manifest
    rev_man_p = REVIEWER_121_DIR / "review_sha.json"
    rev_man = json.loads(rev_man_p.read_text(encoding="utf-8"))
    for rel, exp_h in rev_man.items():
        if sha256_file(PROJECT_ROOT / rel) != exp_h:
            raise GateFailureHalt(f"Reviewer v1.2.1 sealed file modified: {rel}")

    # Verify phase1_errata.md already exists before forward pass
    errata_p = PHASE2_DEV_DIR / "phase1_errata.md"
    if not errata_p.exists() or errata_p.stat().st_size < 500:
        raise GateFailureHalt("phase1_errata.md must be written in v2_3_phase2_dev/ prior to execution!")

    # Verify 6 frozen weights against read-only SQLite DB and v2_2_master/seal.json
    seal_v22 = json.loads(
        (PROJECT_ROOT / "output/Task4/PI_sLSSIM/archive_records/v2_2_master/seal.json").read_text(encoding="utf-8")
    )["weights"]
    conn = sqlite3.connect(sim_db_p.as_uri() + "?mode=ro", uri=True)
    try:
        n_runs, max_rid = conn.execute("SELECT COUNT(*), MAX(run_id) FROM sim_runs").fetchone()
        if (n_runs, max_rid) != (218, 221):
            raise GateFailureHalt(f"Unexpected DB run count/max_id: {(n_runs, max_rid)}")
        weight_records: dict[int, dict[str, Any]] = {}
        for m_group, rid, seed in WEIGHT_SPECS:
            row = conn.execute("SELECT model_name, ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()
            if row is None:
                raise GateFailureHalt(f"Run {rid} missing from sim_runs")
            m_name_db, ckpt_rel = row
            ckpt_abs = PROJECT_ROOT / ckpt_rel
            w_sha = sha256_file(ckpt_abs)
            if w_sha != seal_v22[str(rid)]["ckpt_sha256"]:
                raise GateFailureHalt(f"Weight SHA mismatch for run {rid}: {w_sha}")
            weight_records[rid] = {
                "group": m_group,
                "run_id": rid,
                "seed": seed,
                "db_model_name": m_name_db,
                "ckpt_path": ckpt_rel.replace("\\", "/"),
                "ckpt_abs": ckpt_abs,
                "sha256": w_sha,
            }
    finally:
        conn.close()

    prompt_reviewed_p = PROJECT_ROOT / "exam/prompt/builder/V23_P2_DEV_REVIEWED_121.md"
    prompt_orig_p = PROJECT_ROOT / "exam/prompt/builder/V23_P2_DEV_BUILDER_PROMPT.md"
    proto_json_p = BUILDER_B_P1_DIR / "prediction_protocol_v1_2.json"

    provenance = {
        "utc_start": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU_ONLY",
        "bfloat16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        "hashes": {
            "sim_experiments_db_sha256": sim_sha,
            "experiments_db_sha256": exp_sha,
            "v2_3_builder_b_sha256_manifest": p1_man_sha,
            "v2_3_reviewer_121_review_sha": sha256_file(rev_man_p),
            "prediction_protocol_v1_2_json": sha256_file(proto_json_p),
            "V23_P2_DEV_REVIEWED_121_md": sha256_file(prompt_reviewed_p),
            "V23_P2_DEV_BUILDER_PROMPT_md": sha256_file(prompt_orig_p),
            "generator_config_22201_json": sha256_file(PHASE2_DEV_DIR / "generator_config_22201.json"),
            "phase1_errata_md": sha256_file(errata_p),
            "v23b_phase2_core_py": sha256_file(PROJECT_ROOT / "Task4/PI_sLSSIM/v23b_phase2_core.py"),
            "v23b_phase2_predictors_py": sha256_file(PROJECT_ROOT / "Task4/PI_sLSSIM/v23b_phase2_predictors.py"),
            "v23b_phase2_run_dev_py": sha256_file(Path(__file__).resolve()),
            "weights": {str(rid): rec["sha256"] for rid, rec in weight_records.items()},
        },
    }
    return provenance, weight_records


def load_frozen_models(
    weight_records: dict[int, dict[str, Any]],
    device: torch.device,
) -> dict[int, PIDLsLSSIM_RCAN]:
    """Load the 6 frozen RCAN checkpoints strictly in eval() mode with deterministic settings."""
    models: dict[int, PIDLsLSSIM_RCAN] = {}
    for _, rid, expected_seed in WEIGHT_SPECS:
        rec = weight_records[rid]
        ck = torch.load(str(rec["ckpt_abs"]), map_location="cpu", weights_only=True)
        if int(ck.get("seed", expected_seed)) != expected_seed:
            raise GateFailureHalt(f"Checkpoint {rid} seed mismatch: {ck.get('seed')} != {expected_seed}")
        net = PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0)
        net.load_state_dict(ck["model_state_dict"], strict=True)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
            if not torch.isfinite(p).all():
                raise GateFailureHalt(f"Non-finite parameter in checkpoint {rid}")
        models[rid] = net.to(device)
    return models


@torch.inference_mode()
def infer_single_256(
    model: PIDLsLSSIM_RCAN,
    feat_9ch: np.ndarray,
    psf_256: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype,
    ledger: ModelCallBudgetLedger,
    stage: str,
) -> np.ndarray:
    """Single 256x256 HR forward pass with consistent precision & eval mode across all gates & main matrix.
    Input tensor: float32 (1, 10, 256, 256) -> CUDA autocast(bfloat16) -> float32 output clipped to [0, 1].
    """
    assert feat_9ch.shape == (9, 256, 256) and feat_9ch.dtype == np.float32
    assert psf_256.shape == (1, 256, 256) and psf_256.dtype == np.float32
    if not model.training is False:
        raise GateFailureHalt("Model is NOT in eval() mode!")

    ledger.record_forward(stage=stage, n_fovs=1)
    inp = np.concatenate([feat_9ch, psf_256], axis=0)[None, ...]  # (1, 10, 256, 256) float32
    t_in = torch.from_numpy(inp).to(device=device, dtype=torch.float32)
    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(t_in)
    else:
        out = model(t_in)
    if isinstance(out, (tuple, list)):
        out = out[0]
    pred_f32 = np.clip(out[0, 0].float().cpu().numpy(), 0.0, 1.0).astype(np.float32)
    if not np.all(np.isfinite(pred_f32)):
        raise GateFailureHalt("Non-finite network output encountered!")
    return pred_f32


def check_int14_algebra_conjugate_diff(
    ac_int00: np.ndarray,
    ac_int14: np.ndarray,
) -> float:
    """Item 3 of V23_P2_DEV_REVIEWED_121.md:
    In float64/complex128, phase permutation (0, 2, 1) turns 3-phase DFT sideband C_+ into C_+^* (conjugate).
    Normalize by the max amplitude of ac_int00 so scale is dimensionless O(1), and return
    `max |conj(ac_int00_norm) - ac_int14_norm|`.
    """
    a0 = np.asarray(ac_int00, dtype=np.complex128)
    a14 = np.asarray(ac_int14, dtype=np.complex128)
    scale = max(float(np.max(np.abs(a0))), 1e-12)
    a0_n = a0 / scale
    a14_n = a14 / scale
    return float(np.max(np.abs(np.conj(a0_n) - a14_n)))


def save_failure_diagnostic_and_exit(stage_name: str, reason: str, payload: dict[str, Any]) -> None:
    PHASE2_DEV_DIR.mkdir(parents=True, exist_ok=True)
    fail_path = PHASE2_DEV_DIR / "HALT_FAILURE_DIAGNOSTIC.json"
    doc = {
        "status": "HALTED_ON_HARD_GATE_FAILURE",
        "failed_stage": stage_name,
        "reason": reason,
        "utc_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "diagnostic_payload": payload,
    }
    fail_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"HARD GATE HALT [{stage_name}]: {reason}", file=sys.stderr, flush=True)
    sys.exit(2)


def run_phase2_dev() -> None:
    t_wall_start = time.perf_counter()
    PHASE2_DEV_DIR.mkdir(parents=True, exist_ok=True)

    # Deterministic cuDNN / TF32 settings so identical inputs always yield bit-identical outputs across gates
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if not torch.cuda.is_available():
        raise GateFailureHalt("CUDA GPU required for Phase II frozen model execution!")
    device = torch.device("cuda:0")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.cuda.reset_peak_memory_stats(device)

    # ==========================================================================
    # STEP 0: Read-Only Verification, Signed Rotation Gate & Pre-Score Feature Lock
    # ==========================================================================
    print("[Step 0] Verifying frozen DBs, manifests, 6 weights, CSV widths, and actual signed rotation...", flush=True)
    provenance, weight_records = verify_environment_and_frozen_assets()
    gen_cfg = load_frozen_generator_config()
    assert int(gen_cfg["stream_id"]) == ALLOWED_DEV_STREAM
    k_ref = get_k_ref_cyc_hr(gen_cfg)
    rows35, rows26, csv_width_report = load_reviewer_121_csvs()
    row35_by_id = {r["cond_id"]: r for r in rows35}
    p26_by_id = {r["cond_id"]: r for r in rows26}
    p26_cond_ids = [r["cond_id"] for r in rows26]

    rotation_gate_report = verify_signed_rotation_and_expansion_gate(rows35, rows26, k_ref)
    pre_forward_gate_doc = {
        "gate_name": "Step0_Static_CSV_Width_and_Signed_Rotation_Gate",
        "status": "PASS",
        "csv_column_width_report": csv_width_report,
        "signed_rotation_and_expansion_report": rotation_gate_report,
        "precision_spec": {
            "parameter_math_dtype": "float64",
            "frontend_feature_output_dtype": "float32",
            "model_input_tensor_dtype": "torch.float32",
            "autocast_amp_dtype": str(amp_dtype),
            "model_output_eval_dtype": "float32",
            "cudnn_benchmark": False,
            "cudnn_deterministic": True,
            "allow_tf32": False,
        },
    }
    (PHASE2_DEV_DIR / "gate_step0_signed_rotation_and_csv.json").write_text(
        json.dumps(pre_forward_gate_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"  [PASS] Step 0 signed rotation max_err={rotation_gate_report['max_signed_angle_err_rad']:.3e} rad, "
        f"equal_chord max_err={rotation_gate_report['max_equal_chord_abs_err_cyc_hr']:.3e}",
        flush=True,
    )

    # Generate 18 broadband configs of Dev Stream 22201 in memory (0 model calls)
    print("[Step 0B] Generating 18 broadband configs of Dev Stream 22201 in memory & locking L1/L2/L3/B2/B3 features BEFORE any model call...", flush=True)
    t_gen0 = time.perf_counter()
    dev_samples: list[SyntheticConfigSample] = generate_dev_stream_22201(gen_cfg)
    assert len(dev_samples) == 18

    # Precompute raw-measurement observables & all 468 P_26 feature vectors BEFORE any model score exists!
    raw_obs_by_cfg: list[dict[str, Any]] = []
    prelocked_features_by_cfg_cond: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    samples_summary_meta: list[dict[str, Any]] = []

    for s in dev_samples:
        robs = precompute_raw_sample_observables(s.raw_9_lr, k_ref)
        raw_obs_by_cfg.append(robs)
        for p_row in rows26:
            cid = p_row["cond_id"]
            ec = expand_condition_actual(row35_by_id[cid], k_ref, s.primary_d)
            prelocked_features_by_cfg_cond[(s.config_idx, cid)] = extract_predictor_features_for_row(
                ec, p_row, k_ref, robs
            )
        samples_summary_meta.append(
            {
                "config_idx": s.config_idx,
                "config_id": s.config_id,
                "class_idx": s.class_idx,
                "class_name": s.class_name,
                "local_idx": s.local_idx,
                "primary_d": s.primary_d,
                "phases_0_rad": s.phases_0.tolist(),
                "raw_sha256": sha256_bytes_arr(s.raw_9_lr),
                "gt_sha256": sha256_bytes_arr(s.gt_hr),
                "raw_min_max_mean": [float(s.raw_9_lr.min()), float(s.raw_9_lr.max()), float(s.raw_9_lr.mean())],
                "gt_min_max_mean": [float(s.gt_hr.min()), float(s.gt_hr.max()), float(s.gt_hr.mean())],
                "raw_dc_band_energy_004_018": float(robs["total_band_energy"]),
                "raw_dc_wedge_fractions": robs["e_wedge_raw_dc"].tolist(),
                "raw_aniso_cohs_at_k_ref": robs["cohs_ref"].tolist(),
                "raw_aniso_weights_at_k_ref": robs["w_ref"].tolist(),
            }
        )
    t_gen_elapsed = time.perf_counter() - t_gen0
    print(f"  [PASS] Generated 18 broadband configs & pre-locked 468x(L1/L2/L3/B2/B3) feature rows in {t_gen_elapsed:.2f}s (0 model calls).", flush=True)

    # Load 6 frozen weights
    models = load_frozen_models(weight_records, device)
    psf_256 = make_psf_channel(256, 256)
    ledger = ModelCallBudgetLedger(max_calls=MAX_BUDGET_FORWARDS)

    t_gpu_start = time.perf_counter()

    # Cache for main matrix results so INT-00 and INT-14 are NEVER re-evaluated in Step 2!
    # Key: (config_idx, cond_id) -> dict with HookFrontendResult & per-weight outputs/scores
    condition_eval_cache: dict[tuple[int, str], dict[str, Any]] = {}
    zero_anchor_by_cfg: dict[int, dict[str, np.ndarray]] = {}

    # ==========================================================================
    # STEP 1A & 1B: Native INT-00 (108 calls) vs Hook INT-00 (108 calls) & Gate-0
    # ==========================================================================
    print("[Step 1A/1B] Running Native INT-00 (108 calls) vs Hook INT-00 (108 calls) parity & Gate-0 broadband quality check...", flush=True)
    native_parity_per_cfg: list[dict[str, Any]] = []
    max_feat_diff_two = 0.0
    max_feat_diff_aniso = 0.0
    max_pred_diff_all = 0.0
    max_hf15_diff_all = 0.0
    gate0_both_pass_count = 0

    for s in dev_samples:
        ec0 = expand_condition_actual(row35_by_id["INT-00"], k_ref, s.primary_d)

        # Independent native paths (Item 3 of V23_P2_DEV_REVIEWED_121.md)
        feat_two_native = native_two_transferred(s.raw_9_lr, k_ref.copy()).astype(np.float32)
        feat_aniso_native = native_aniso_9ch(s.raw_9_lr, cutoff_hr=0.21, known_carriers_cyc_hr=k_ref.copy()).astype(np.float32)

        # Independent hooked paths under test
        hook_two_0 = hooked_two_stage_frontend(s.raw_9_lr, ec0, phi0_zero_two=None)
        hook_aniso_0 = hooked_aniso_frontend(s.raw_9_lr, ec0, phi0_zero_aniso=None, w_orient_zero_aniso=None)

        # Lock pipeline-specific zero-point anchors (strictly isolated per pipeline!)
        zero_anchor_by_cfg[s.config_idx] = {
            "phi0_zero_two": hook_two_0.phi_actual.copy(),
            "phi0_zero_aniso": hook_aniso_0.phi_actual.copy(),
            "w_orient_zero_aniso": hook_aniso_0.w_orient_actual.copy(),
            "ac_two_0": hook_two_0.ac_lr_complex.copy(),
            "ac_aniso_0": hook_aniso_0.ac_lr_complex.copy(),
            "feat_two_0": hook_two_0.feat_9ch.copy(),
            "feat_aniso_0": hook_aniso_0.feat_9ch.copy(),
        }

        fdiff_two = float(np.max(np.abs(feat_two_native - hook_two_0.feat_9ch)))
        fdiff_aniso = float(np.max(np.abs(feat_aniso_native - hook_aniso_0.feat_9ch)))
        max_feat_diff_two = max(max_feat_diff_two, fdiff_two)
        max_feat_diff_aniso = max(max_feat_diff_aniso, fdiff_aniso)

        native_preds_cfg: dict[int, np.ndarray] = {}
        hook_preds_cfg: dict[int, np.ndarray] = {}
        per_weight_scores_0: dict[int, dict[str, float]] = {}
        cfg_max_pred_diff = 0.0
        cfg_max_hf15_diff = 0.0

        for m_group, rid, seed in WEIGHT_SPECS:
            f_nat = feat_two_native if m_group == "Two" else feat_aniso_native
            f_hk = hook_two_0.feat_9ch if m_group == "Two" else hook_aniso_0.feat_9ch

            p_nat = infer_single_256(models[rid], f_nat, psf_256, device, amp_dtype, ledger, "step1a_native_int00")
            p_hk = infer_single_256(models[rid], f_hk, psf_256, device, amp_dtype, ledger, "step1b_hook_int00")

            native_preds_cfg[rid] = p_nat
            hook_preds_cfg[rid] = p_hk

            hf15_nat = compute_hf_band_corr(p_nat, s.gt_hr, 0.15, 0.30)
            hf15_hk = compute_hf_band_corr(p_hk, s.gt_hr, 0.15, 0.30)
            hf22_hk = compute_hf_band_corr(p_hk, s.gt_hr, 0.22, 0.34)

            p_diff = float(np.max(np.abs(p_nat - p_hk)))
            h_diff = abs(hf15_nat - hf15_hk)
            cfg_max_pred_diff = max(cfg_max_pred_diff, p_diff)
            cfg_max_hf15_diff = max(cfg_max_hf15_diff, h_diff)
            max_pred_diff_all = max(max_pred_diff_all, p_diff)
            max_hf15_diff_all = max(max_hf15_diff_all, h_diff)

            per_weight_scores_0[rid] = {
                "hf15": hf15_hk,
                "hf22": hf22_hk,
                "native_hf15": hf15_nat,
                "native_vs_hook_pred_max_abs_diff": p_diff,
                "native_vs_hook_hf15_abs_diff": h_diff,
            }

        two_hf15_mean = float(np.mean([per_weight_scores_0[r]["hf15"] for r in (138, 141, 142)]))
        aniso_hf15_mean = float(np.mean([per_weight_scores_0[r]["hf15"] for r in (173, 195, 197)]))
        two_pass = two_hf15_mean > 0.50
        aniso_pass = aniso_hf15_mean > 0.50
        both_pass = bool(two_pass and aniso_pass)
        if both_pass:
            gate0_both_pass_count += 1

        native_parity_per_cfg.append(
            {
                "config_idx": s.config_idx,
                "config_id": s.config_id,
                "class_name": s.class_name,
                "primary_d": s.primary_d,
                "feat_two_max_abs_diff": fdiff_two,
                "feat_aniso_max_abs_diff": fdiff_aniso,
                "pred_max_abs_diff_across_6_weights": cfg_max_pred_diff,
                "hf15_max_abs_diff_across_6_weights": cfg_max_hf15_diff,
                "two_3seed_mean_hf15": two_hf15_mean,
                "aniso_3seed_mean_hf15": aniso_hf15_mean,
                "gate0_two_gt_050": two_pass,
                "gate0_aniso_gt_050": aniso_pass,
                "gate0_joint_pass": both_pass,
            }
        )

        # Cache INT-00 hook evaluation for Step 2 reuse (keep pred_by_rid transiently until Step 1C INT-14 check finishes)
        condition_eval_cache[(s.config_idx, "INT-00")] = {
            "ec": ec0,
            "hook_two": hook_two_0,
            "hook_aniso": hook_aniso_0,
            "pred_by_rid": hook_preds_cfg,
            "scores_by_rid": {rid: {"hf15": per_weight_scores_0[rid]["hf15"], "hf22": per_weight_scores_0[rid]["hf22"]} for _, rid, _ in WEIGHT_SPECS},
        }

    assert ledger.total_forward_fovs == 216
    parity_pass = (max_pred_diff_all < 1e-5) and (max_hf15_diff_all < 1e-5)
    gate0_pass = gate0_both_pass_count >= 17

    step1ab_summary = {
        "forwards_used_cumulative": ledger.total_forward_fovs,
        "native_int00_forwards": ledger.by_stage["step1a_native_int00"],
        "hook_int00_forwards": ledger.by_stage["step1b_hook_int00"],
        "native_vs_hook_parity": {
            "tol": 1e-5,
            "max_feat_two_abs_diff": max_feat_diff_two,
            "max_feat_aniso_abs_diff": max_feat_diff_aniso,
            "max_pred_abs_diff": max_pred_diff_all,
            "max_hf15_abs_diff": max_hf15_diff_all,
            "pass": parity_pass,
        },
        "broadband_gate0": {
            "threshold_hf15": 0.50,
            "min_required_joint_configs": 17,
            "n_total_configs": 18,
            "joint_passing_configs": gate0_both_pass_count,
            "two_passing_configs": sum(1 for r in native_parity_per_cfg if r["gate0_two_gt_050"]),
            "aniso_passing_configs": sum(1 for r in native_parity_per_cfg if r["gate0_aniso_gt_050"]),
            "mean_two_hf15_across_18": float(np.mean([r["two_3seed_mean_hf15"] for r in native_parity_per_cfg])),
            "min_two_hf15_across_18": float(np.min([r["two_3seed_mean_hf15"] for r in native_parity_per_cfg])),
            "mean_aniso_hf15_across_18": float(np.mean([r["aniso_3seed_mean_hf15"] for r in native_parity_per_cfg])),
            "min_aniso_hf15_across_18": float(np.min([r["aniso_3seed_mean_hf15"] for r in native_parity_per_cfg])),
            "pass": gate0_pass,
        },
        "per_config": native_parity_per_cfg,
    }

    if not parity_pass:
        save_failure_diagnostic_and_exit("Step1A_INT00_Native_Hook_Parity", f"max_pred_diff={max_pred_diff_all}, max_hf15_diff={max_hf15_diff_all}", step1ab_summary)
    if not gate0_pass:
        save_failure_diagnostic_and_exit("Step1B_Gate0_Broadband_ZeroPoint", f"Only {gate0_both_pass_count}/18 configs passed joint HF15 > 0.50 (need >=17/18)", step1ab_summary)

    print(
        f"  [PASS] Native vs Hook INT-00 max_pred_diff={max_pred_diff_all:.3e} (<1e-5); "
        f"Gate-0 joint passing={gate0_both_pass_count}/18 (Two mean={step1ab_summary['broadband_gate0']['mean_two_hf15_across_18']:.4f}, "
        f"Aniso mean={step1ab_summary['broadband_gate0']['mean_aniso_hf15_across_18']:.4f}).",
        flush=True,
    )

    # ==========================================================================
    # STEP 1C: INT-14 Algebraic Compensation Gate (108 calls; cumulative = 324)
    # ==========================================================================
    print("[Step 1C] Running INT-14 algebraic compensation gate (108 calls)...", flush=True)
    int14_per_cfg: list[dict[str, Any]] = []
    max_alg_diff = 0.0
    max_int14_feat_diff = 0.0
    max_int14_out_diff = 0.0

    for s in dev_samples:
        ec14 = expand_condition_actual(row35_by_id["INT-14"], k_ref, s.primary_d)
        za = zero_anchor_by_cfg[s.config_idx]
        c0_entry = condition_eval_cache[(s.config_idx, "INT-00")]

        hook_two_14 = hooked_two_stage_frontend(s.raw_9_lr, ec14, phi0_zero_two=za["phi0_zero_two"])
        hook_aniso_14 = hooked_aniso_frontend(
            s.raw_9_lr,
            ec14,
            phi0_zero_aniso=za["phi0_zero_aniso"],
            w_orient_zero_aniso=za["w_orient_zero_aniso"],
        )

        alg_diff_two = check_int14_algebra_conjugate_diff(za["ac_two_0"], hook_two_14.ac_lr_complex)
        alg_diff_aniso = check_int14_algebra_conjugate_diff(za["ac_aniso_0"], hook_aniso_14.ac_lr_complex)
        alg_diff_cfg = max(alg_diff_two, alg_diff_aniso)

        feat_diff_two_14 = float(np.max(np.abs(hook_two_14.feat_9ch - za["feat_two_0"])))
        feat_diff_aniso_14 = float(np.max(np.abs(hook_aniso_14.feat_9ch - za["feat_aniso_0"])))
        feat_diff_cfg = max(feat_diff_two_14, feat_diff_aniso_14)

        out_diff_cfg = 0.0
        scores_14: dict[int, dict[str, float]] = {}
        for m_group, rid, _ in WEIGHT_SPECS:
            f14 = hook_two_14.feat_9ch if m_group == "Two" else hook_aniso_14.feat_9ch
            p14 = infer_single_256(models[rid], f14, psf_256, device, amp_dtype, ledger, "step1c_hook_int14")
            p0 = c0_entry["pred_by_rid"][rid]
            od = float(np.max(np.abs(p14 - p0)))
            out_diff_cfg = max(out_diff_cfg, od)
            scores_14[rid] = {
                "hf15": compute_hf_band_corr(p14, s.gt_hr, 0.15, 0.30),
                "hf22": compute_hf_band_corr(p14, s.gt_hr, 0.22, 0.34),
            }

        max_alg_diff = max(max_alg_diff, alg_diff_cfg)
        max_int14_feat_diff = max(max_int14_feat_diff, feat_diff_cfg)
        max_int14_out_diff = max(max_int14_out_diff, out_diff_cfg)

        int14_per_cfg.append(
            {
                "config_idx": s.config_idx,
                "config_id": s.config_id,
                "algebra_conjugate_max_abs_diff_two": alg_diff_two,
                "algebra_conjugate_max_abs_diff_aniso": alg_diff_aniso,
                "feature_max_abs_diff_two": feat_diff_two_14,
                "feature_max_abs_diff_aniso": feat_diff_aniso_14,
                "network_output_max_abs_diff_6weights": out_diff_cfg,
            }
        )

        # Drop transient full HR prediction arrays from INT-00 cache to save RAM, keep scalar scores & hook meta
        del c0_entry["pred_by_rid"]
        del za["feat_two_0"]
        del za["feat_aniso_0"]
        del za["ac_two_0"]
        del za["ac_aniso_0"]

        condition_eval_cache[(s.config_idx, "INT-14")] = {
            "ec": ec14,
            "hook_two": hook_two_14,
            "hook_aniso": hook_aniso_14,
            "scores_by_rid": scores_14,
        }

    assert ledger.total_forward_fovs == 324
    int14_pass = (max_alg_diff < 1e-12) and (max_int14_feat_diff < 1e-5) and (max_int14_out_diff < 1e-4)
    step1c_summary = {
        "forwards_used_cumulative": ledger.total_forward_fovs,
        "int14_forwards": ledger.by_stage["step1c_hook_int14"],
        "tolerances": {"algebra": 1e-12, "feature": 1e-5, "network_output": 1e-4},
        "max_algebra_conjugate_abs_diff": max_alg_diff,
        "max_feature_abs_diff": max_int14_feat_diff,
        "max_network_output_abs_diff": max_int14_out_diff,
        "pass": int14_pass,
        "per_config": int14_per_cfg,
    }
    if not int14_pass:
        save_failure_diagnostic_and_exit(
            "Step1C_INT14_Algebraic_Compensation",
            f"alg={max_alg_diff:.3e}, feat={max_int14_feat_diff:.3e}, out={max_int14_out_diff:.3e}",
            step1c_summary,
        )

    print(
        f"  [PASS] INT-14 compensation max_alg={max_alg_diff:.3e} (<1e-12), "
        f"max_feat={max_int14_feat_diff:.3e} (<1e-5), max_out={max_int14_out_diff:.3e} (<1e-4).",
        flush=True,
    )

    # ==========================================================================
    # STEP 2: Remaining 33 Conditions Matrix (3,456 calls; total = 3,888)
    # Run INT-15a/b and INT-17a/b FIRST to enforce immediate circuit-breaker on INT-17 Two invariance!
    # ==========================================================================
    print("[Step 2] Running INT-15a/b & INT-17a/b first for Two-stage invariance gate, then remaining conditions...", flush=True)
    priority_cids = ["INT-15a", "INT-15b", "INT-17a", "INT-17b"]
    other_cids = [r["cond_id"] for r in rows35 if r["cond_id"] not in ("INT-00", "INT-14", *priority_cids)]
    execution_order_step2 = priority_cids + other_cids
    assert len(execution_order_step2) == 33

    int17_two_pred_cache: dict[tuple[int, str, int], np.ndarray] = {}
    int17_invariance_per_cfg: list[dict[str, Any]] = []
    max_int17_two_pred_diff = 0.0
    max_int17_two_hf15_diff = 0.0
    max_int17_two_feat_diff = 0.0

    for cid in execution_order_step2:
        row_c = row35_by_id[cid]
        for s in dev_samples:
            key = (s.config_idx, cid)
            if key in condition_eval_cache:
                ledger.cache_hits += 6
                continue

            ec = expand_condition_actual(row_c, k_ref, s.primary_d)
            za = zero_anchor_by_cfg[s.config_idx]
            hook_two = hooked_two_stage_frontend(s.raw_9_lr, ec, phi0_zero_two=za["phi0_zero_two"])
            hook_aniso = hooked_aniso_frontend(
                s.raw_9_lr,
                ec,
                phi0_zero_aniso=za["phi0_zero_aniso"],
                w_orient_zero_aniso=za["w_orient_zero_aniso"],
            )

            scores_c: dict[int, dict[str, float]] = {}
            for m_group, rid, _ in WEIGHT_SPECS:
                ft = hook_two.feat_9ch if m_group == "Two" else hook_aniso.feat_9ch
                pred = infer_single_256(models[rid], ft, psf_256, device, amp_dtype, ledger, "step2_remaining_matrix")
                scores_c[rid] = {
                    "hf15": compute_hf_band_corr(pred, s.gt_hr, 0.15, 0.30),
                    "hf22": compute_hf_band_corr(pred, s.gt_hr, 0.22, 0.34),
                }
                if cid in ("INT-15a", "INT-15b", "INT-17a", "INT-17b") and m_group == "Two":
                    int17_two_pred_cache[(s.config_idx, cid, rid)] = pred

            condition_eval_cache[key] = {
                "ec": ec,
                "hook_two": hook_two,
                "hook_aniso": hook_aniso,
                "scores_by_rid": scores_c,
            }

        # Immediately after INT-17b finishes (only 4*18*6 = 432 additional calls), verify INT-17 Two invariance!
        if cid == "INT-17b":
            for s in dev_samples:
                j = s.config_idx
                for c15, c17 in (("INT-15a", "INT-17a"), ("INT-15b", "INT-17b")):
                    f15 = condition_eval_cache[(j, c15)]["hook_two"].feat_9ch
                    f17 = condition_eval_cache[(j, c17)]["hook_two"].feat_9ch
                    fd = float(np.max(np.abs(f17 - f15)))
                    pd_max = max(
                        float(np.max(np.abs(int17_two_pred_cache[(j, c17, rid)] - int17_two_pred_cache[(j, c15, rid)])))
                        for rid in (138, 141, 142)
                    )
                    hd_max = max(
                        abs(
                            condition_eval_cache[(j, c17)]["scores_by_rid"][rid]["hf15"]
                            - condition_eval_cache[(j, c15)]["scores_by_rid"][rid]["hf15"]
                        )
                        for rid in (138, 141, 142)
                    )
                    max_int17_two_feat_diff = max(max_int17_two_feat_diff, fd)
                    max_int17_two_pred_diff = max(max_int17_two_pred_diff, pd_max)
                    max_int17_two_hf15_diff = max(max_int17_two_hf15_diff, hd_max)
                    int17_invariance_per_cfg.append(
                        {
                            "config_idx": j,
                            "pair": f"{c17}_vs_{c15}",
                            "two_feat_max_abs_diff": fd,
                            "two_pred_max_abs_diff": pd_max,
                            "two_hf15_max_abs_diff": hd_max,
                        }
                    )
            int17_two_pred_cache.clear()
            if max_int17_two_pred_diff >= 1e-6 or max_int17_two_hf15_diff >= 1e-6:
                save_failure_diagnostic_and_exit(
                    "Step2_INT17_TwoStage_Invariance",
                    f"max_pred_diff={max_int17_two_pred_diff:.3e}, max_hf15_diff={max_int17_two_hf15_diff:.3e}",
                    {"per_cfg": int17_invariance_per_cfg, "forwards_used": ledger.total_forward_fovs},
                )
            print(
                f"  [PASS] INT-17 Two-stage invariance max_pred_diff={max_int17_two_pred_diff:.3e} (<1e-6) "
                f"at cumulative forwards={ledger.total_forward_fovs}.",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_gpu_elapsed = time.perf_counter() - t_gpu_start
    peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))
    peak_vram_reserved_bytes = int(torch.cuda.max_memory_reserved(device))

    # Verify exact budget accounting: 108 native + 18*35*6 (3780) = 3888
    assert len(condition_eval_cache) == 18 * 35 == 630
    assert ledger.total_forward_fovs == 3888
    print(
        f"  [PASS] Completed full 18x35x6 dev matrix: total_forwards={ledger.total_forward_fovs}/{MAX_BUDGET_FORWARDS}, "
        f"GPU time={t_gpu_elapsed:.2f}s, peak VRAM={peak_vram_bytes / (1024**2):.1f} MiB.",
        flush=True,
    )

    # ==========================================================================
    # Assemble 18x35x6 Per-Run CSV & 18x35 Aggregated CSV (with actual k, phi, w, coh)
    # ==========================================================================
    per_run_rows_3780: list[dict[str, Any]] = []
    agg_rows_630: list[dict[str, Any]] = []
    agg_by_cfg_cond: dict[tuple[int, str], dict[str, Any]] = {}
    rows_468_for_fitting: list[dict[str, Any]] = []

    for s in dev_samples:
        j = s.config_idx
        # Baseline INT-00 scores for G_base
        s0 = condition_eval_cache[(j, "INT-00")]["scores_by_rid"]
        two0_15 = float(np.mean([s0[r]["hf15"] for r in (138, 141, 142)]))
        aniso0_15 = float(np.mean([s0[r]["hf15"] for r in (173, 195, 197)]))
        g_base_15 = aniso0_15 - two0_15

        two0_22 = float(np.mean([s0[r]["hf22"] for r in (138, 141, 142)]))
        aniso0_22 = float(np.mean([s0[r]["hf22"] for r in (173, 195, 197)]))
        g_base_22 = aniso0_22 - two0_22

        # Drop-seed-42 baseline (seeds 123, 2026 only -> Two: 141,142; Aniso: 195,197)
        g_base_15_no42 = float(np.mean([s0[r]["hf15"] for r in (195, 197)]) - np.mean([s0[r]["hf15"] for r in (141, 142)]))

        for r35 in rows35:
            cid = r35["cond_id"]
            entry = condition_eval_cache[(j, cid)]
            ec: ExpandedCondition = entry["ec"]
            ht: HookFrontendResult = entry["hook_two"]
            ha: HookFrontendResult = entry["hook_aniso"]
            sc = entry["scores_by_rid"]

            # Assert Two and Aniso received the exact same k_actual == ec.k_hat
            if not (np.allclose(ht.k_actual, ec.k_hat, atol=1e-15) and np.allclose(ha.k_actual, ec.k_hat, atol=1e-15)):
                raise GateFailureHalt(f"k_actual mismatch on ({j}, {cid})")

            for m_group, rid, seed in WEIGHT_SPECS:
                hk = ht if m_group == "Two" else ha
                per_run_rows_3780.append(
                    {
                        "stream_id": ALLOWED_DEV_STREAM,
                        "config_idx": j,
                        "config_id": s.config_id,
                        "class_name": s.class_name,
                        "primary_d": s.primary_d,
                        "cond_id": cid,
                        "is_prediction_condition": int(ec.is_prediction_condition),
                        "model_group": m_group,
                        "run_id": rid,
                        "seed": seed,
                        "hf15": round(sc[rid]["hf15"], 10),
                        "hf22": round(sc[rid]["hf22"], 10),
                        "d60_deg": round(ec.d60_deg, 10),
                        "k_actual_json": json.dumps([[round(float(x), 12) for x in row] for row in hk.k_actual]),
                        "phi_actual_json": json.dumps([round(float(x), 10) for x in hk.phi_actual]),
                        "coh_actual_json": json.dumps([round(float(x), 10) for x in hk.coh_actual]),
                        "w_orient_actual_json": json.dumps([round(float(x), 10) for x in hk.w_orient_actual]),
                    }
                )

            two_15 = float(np.mean([sc[r]["hf15"] for r in (138, 141, 142)]))
            aniso_15 = float(np.mean([sc[r]["hf15"] for r in (173, 195, 197)]))
            g_15 = aniso_15 - two_15
            i_15 = 0.0 if cid == "INT-00" else (g_15 - g_base_15)

            two_22 = float(np.mean([sc[r]["hf22"] for r in (138, 141, 142)]))
            aniso_22 = float(np.mean([sc[r]["hf22"] for r in (173, 195, 197)]))
            g_22 = aniso_22 - two_22
            i_22 = 0.0 if cid == "INT-00" else (g_22 - g_base_22)

            g_15_no42 = float(np.mean([sc[r]["hf15"] for r in (195, 197)]) - np.mean([sc[r]["hf15"] for r in (141, 142)]))
            i_15_no42 = 0.0 if cid == "INT-00" else (g_15_no42 - g_base_15_no42)

            agg_rec = {
                "stream_id": ALLOWED_DEV_STREAM,
                "config_idx": j,
                "config_id": s.config_id,
                "class_name": s.class_name,
                "primary_d": s.primary_d,
                "cond_id": cid,
                "perturbation_type": ec.perturbation_type,
                "phase_mode": ec.phase_mode,
                "weight_mode": ec.weight_mode,
                "is_prediction_condition": int(ec.is_prediction_condition),
                "d60_deg": ec.d60_deg,
                "two_hf15_mean": two_15,
                "aniso_hf15_mean": aniso_15,
                "G_hf15": g_15,
                "I_hf15": i_15,
                "I_hf15_drop_s42": i_15_no42,
                "two_hf22_mean": two_22,
                "aniso_hf22_mean": aniso_22,
                "G_hf22": g_22,
                "I_hf22": i_22,
                "k_actual_json": json.dumps(ha.k_actual.tolist()),
                "two_phi_actual_json": json.dumps(ht.phi_actual.tolist()),
                "aniso_phi_actual_json": json.dumps(ha.phi_actual.tolist()),
                "two_coh_actual_json": json.dumps(ht.coh_actual.tolist()),
                "aniso_coh_actual_json": json.dumps(ha.coh_actual.tolist()),
                "aniso_w_orient_actual_json": json.dumps(ha.w_orient_actual.tolist()),
            }
            agg_rows_630.append(agg_rec)
            agg_by_cfg_cond[(j, cid)] = agg_rec

            if ec.is_prediction_condition:
                rows_468_for_fitting.append(
                    {
                        "config_idx": j,
                        "config_id": s.config_id,
                        "cond_id": cid,
                        "I_hf15": i_15,
                        "I_hf22": i_22,
                        "features": prelocked_features_by_cfg_cond[(j, cid)],
                    }
                )

    assert len(per_run_rows_3780) == 3780
    assert len(agg_rows_630) == 630
    assert len(rows_468_for_fitting) == 468

    # Also summarize INT-13 negative algebraic reference (reverse phase order +k_ref)
    int13_two_drop = float(
        np.mean([agg_by_cfg_cond[(j, "INT-13")]["two_hf15_mean"] - agg_by_cfg_cond[(j, "INT-00")]["two_hf15_mean"] for j in range(18)])
    )
    int13_aniso_drop = float(
        np.mean([agg_by_cfg_cond[(j, "INT-13")]["aniso_hf15_mean"] - agg_by_cfg_cond[(j, "INT-00")]["aniso_hf15_mean"] for j in range(18)])
    )

    # ==========================================================================
    # STEP 3: Predictor Fitting, Standardized Rank/VIF Check & Parameter Lock (CPU)
    # ==========================================================================
    print("[Step 3] Verifying standardized design matrix rank/VIF, fitting Ridge (alpha=1.0), and computing LOO thresholds...", flush=True)
    t_fit0 = time.perf_counter()
    locked_predictors_doc = fit_and_lock_dev_predictors(rows_468_for_fitting, p26_cond_ids)
    locked_predictors_doc["provenance_hashes"] = provenance["hashes"]
    family_m_dev_doc = compute_dev_family_m_diagnostics(agg_by_cfg_cond, samples_summary_meta)
    t_fit_elapsed = time.perf_counter() - t_fit0

    # ==========================================================================
    # Write All Phase II Dev Artifacts
    # ==========================================================================
    write_csv_dicts(PHASE2_DEV_DIR / "dev_22201_per_run_3780.csv", per_run_rows_3780)
    write_csv_dicts(PHASE2_DEV_DIR / "dev_22201_aggregated_630.csv", agg_rows_630)

    # Save 468-row feature & target table for independent deterministic replay of Step 3
    p26_feature_rows_csv: list[dict[str, Any]] = []
    for r in rows_468_for_fitting:
        fdict = r["features"]
        row_out: dict[str, Any] = {
            "config_idx": r["config_idx"],
            "config_id": r["config_id"],
            "cond_id": r["cond_id"],
            "I_hf15": r["I_hf15"],
            "I_hf22": r["I_hf22"],
        }
        for m_k in ("L1", "L2", "L3", "B2", "B3"):
            for idx_f, val_f in enumerate(fdict[m_k]):
                row_out[f"{m_k}_f{idx_f+1}"] = float(val_f)
        p26_feature_rows_csv.append(row_out)
    write_csv_dicts(PHASE2_DEV_DIR / "dev_22201_p26_features_468.csv", p26_feature_rows_csv)

    gates_report_doc = {
        "stream_id": ALLOWED_DEV_STREAM,
        "blind_stream_22202_status": "UNTOUCHED_CLOSED_ZERO_ACCESS",
        "provenance": provenance,
        "samples_manifest_22201": samples_summary_meta,
        "step0_static_and_signed_rotation": pre_forward_gate_doc,
        "step1ab_native_parity_and_gate0": step1ab_summary,
        "step1c_int14_algebraic_compensation": step1c_summary,
        "step2_int17_two_stage_invariance": {
            "tol": 1e-6,
            "max_two_feat_abs_diff": max_int17_two_feat_diff,
            "max_two_pred_abs_diff": max_int17_two_pred_diff,
            "max_two_hf15_abs_diff": max_int17_two_hf15_diff,
            "pass": True,
            "per_config": int17_invariance_per_cfg,
        },
        "int13_negative_algebraic_reference_descriptive": {
            "mean_two_hf15_change_vs_int00": int13_two_drop,
            "mean_aniso_hf15_change_vs_int00": int13_aniso_drop,
        },
    }
    (PHASE2_DEV_DIR / "gate_verification_22201.json").write_text(
        json.dumps(gates_report_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (PHASE2_DEV_DIR / "dev_family_m_diagnostics_22201.json").write_text(
        json.dumps(family_m_dev_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (PHASE2_DEV_DIR / "dev_locked_predictors.json").write_text(
        json.dumps(locked_predictors_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    t_wall_total = time.perf_counter() - t_wall_start
    # Compute archive size before writing final compute ledger & manifest
    prelim_bytes = sum(p.stat().st_size for p in PHASE2_DEV_DIR.glob("*") if p.is_file())
    compute_ledger_doc = {
        "stream_id": ALLOWED_DEV_STREAM,
        "authorized_max_forwards": MAX_BUDGET_FORWARDS,
        "actual_total_model_forwards": ledger.total_forward_fovs,
        "actual_torch_batch_invocations": ledger.total_torch_batch_invocations,
        "forwards_by_stage": ledger.by_stage,
        "duplicate_forward_calls": 0,
        "cache_hits_reused_from_step1": 18 * 2 * 6,  # INT-00 (108) and INT-14 (108) reused cleanly without re-calling
        "neural_network_training_steps": 0,
        "db_write_operations": 0,
        "blind_stream_22202_calls": 0,
        "gpu_device": provenance["gpu_name"],
        "amp_dtype": str(amp_dtype),
        "peak_vram_allocated_mib": round(peak_vram_bytes / (1024.0 ** 2), 3),
        "peak_vram_reserved_mib": round(peak_vram_reserved_bytes / (1024.0 ** 2), 3),
        "timing_seconds": {
            "broadband_generation_and_prelock_features_cpu_s": round(t_gen_elapsed, 3),
            "model_inference_and_frontends_wall_s": round(t_gpu_elapsed, 3),
            "step3_predictor_fitting_and_bootstrap_cpu_s": round(t_fit_elapsed, 3),
            "total_script_wall_s": round(t_wall_total, 3),
        },
        "archive_storage_prelim_bytes": prelim_bytes,
        "archive_storage_prelim_mib": round(prelim_bytes / (1024.0 ** 2), 3),
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (PHASE2_DEV_DIR / "compute_storage_ledger_22201.json").write_text(
        json.dumps(compute_ledger_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Final post-run DB hash check (prove ZERO DB drift!)
    assert sha256_file(PROJECT_ROOT / "db/sim_experiments.db") == SIM_DB_EXPECTED_SHA
    assert sha256_file(PROJECT_ROOT / "db/experiments.db") == EXP_DB_EXPECTED_SHA

    print(
        f"[DONE] Phase II Dev Stream 22201 completed cleanly in {t_wall_total:.2f}s. "
        f"dev_locked_predictors.json SHA-256 = {sha256_file(PHASE2_DEV_DIR / 'dev_locked_predictors.json')}",
        flush=True,
    )


def sha256_bytes_arr(arr: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def write_csv_dicts(path: Path, rows: list[dict[str, Any]]) -> None:
    assert rows, f"Empty rows for {path}"
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run_phase2_dev()
