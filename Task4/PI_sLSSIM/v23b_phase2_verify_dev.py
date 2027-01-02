"""ImageRevival v2.3 Phase II — Read-Only Verification of Circuit-Breaker Halt State (Dev Stream 22201 ONLY).

Verifies (with ZERO GPU forward passes, ZERO DB writes, ZERO 22202 access):
  1. `db/sim_experiments.db` and `db/experiments.db` SHA-256 unchanged from R221 baseline;
  2. `v2_3_builder_b/sha256_manifest.json` (13 files) and `v2_3_reviewer_121/review_sha.json` (7 files) untouched;
  3. All files in `v2_3_phase2_dev/sha256_manifest.json` match their exact SHA-256 hashes;
  4. Re-executes `verify_signed_rotation_and_expansion_gate` (including positive & negative sign-inversion
     negative controls) and CSV column-width checks on `v2_3_reviewer_121/` CSVs;
  5. Verifies the recorded Step 1A/1B circuit-breaker halt artifact `HALT_FAILURE_DIAGNOSTIC.json`
     and `compute_storage_ledger_22201.json`:
       - Native vs Hook `INT-00` parity passed (`max_pred_abs_diff = 0.0 < 1e-5`, `max_hf15_abs_diff = 0.0 < 1e-5`);
       - Broadband `Gate-0` (`HF15 > 0.50` on `>= 17/18` joint configs) failed (`6/18` joint passing) and
         triggered immediate halt at `216 / 3,888` forwards (`108` native + `108` hook), saving `3,672` forwards;
       - Zero neural network training, zero DB writes, zero blind stream `22202` access.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM.v23b_phase2_core import (
    BUILDER_B_P1_DIR,
    PHASE2_DEV_DIR,
    REVIEWER_121_DIR,
    get_k_ref_cyc_hr,
    load_frozen_generator_config,
    load_reviewer_121_csvs,
    sha256_file,
    verify_signed_rotation_and_expansion_gate,
)
from Task4.PI_sLSSIM.v23b_phase2_run_dev import (
    EXP_DB_EXPECTED_SHA,
    MAX_BUDGET_FORWARDS,
    P1_MANIFEST_EXPECTED_SHA,
    SIM_DB_EXPECTED_SHA,
)


def main() -> None:
    if not __debug__:
        raise RuntimeError("Assertions must be enabled (`python` without `-O`).")

    # 1. Frozen DBs & upstream manifests untouched
    assert sha256_file(PROJECT_ROOT / "db/sim_experiments.db") == SIM_DB_EXPECTED_SHA
    assert sha256_file(PROJECT_ROOT / "db/experiments.db") == EXP_DB_EXPECTED_SHA

    p1_man_p = BUILDER_B_P1_DIR / "sha256_manifest.json"
    assert sha256_file(p1_man_p) == P1_MANIFEST_EXPECTED_SHA
    p1_man = json.loads(p1_man_p.read_text(encoding="utf-8"))
    assert len(p1_man) == 13 and all(sha256_file(PROJECT_ROOT / k) == v for k, v in p1_man.items())

    rev_man = json.loads((REVIEWER_121_DIR / "review_sha.json").read_text(encoding="utf-8"))
    assert len(rev_man) == 7 and all(sha256_file(PROJECT_ROOT / k) == v for k, v in rev_man.items())

    # 2. Phase II manifest integrity check
    p2_man_p = PHASE2_DEV_DIR / "sha256_manifest.json"
    assert p2_man_p.exists(), "Missing v2_3_phase2_dev/sha256_manifest.json"
    p2_man = json.loads(p2_man_p.read_text(encoding="utf-8"))
    for rel, exp_sha in p2_man.items():
        fp = PROJECT_ROOT / rel
        assert fp.exists(), f"Missing file in Phase II manifest: {rel}"
        act_sha = sha256_file(fp)
        assert act_sha == exp_sha, f"SHA-256 mismatch on {rel}: {act_sha} != {exp_sha}"

    # 3. Re-verify signed rotation & CSV column width gate on actual expansion function
    cfg = load_frozen_generator_config()
    assert cfg["stream_id"] == 22201
    k_ref = get_k_ref_cyc_hr(cfg)
    rows35, rows26, width_rep = load_reviewer_121_csvs()
    assert width_rep["csv35"]["uniform_width_pass"] and width_rep["csv26"]["uniform_width_pass"]
    rot_rep = verify_signed_rotation_and_expansion_gate(rows35, rows26, k_ref)
    assert rot_rep["status"] == "PASS" and rot_rep["max_signed_angle_err_rad"] < 1e-12

    # 4. Verify HALT_FAILURE_DIAGNOSTIC.json & compute_storage_ledger_22201.json
    halt_doc = json.loads((PHASE2_DEV_DIR / "HALT_FAILURE_DIAGNOSTIC.json").read_text(encoding="utf-8"))
    ledger = json.loads((PHASE2_DEV_DIR / "compute_storage_ledger_22201.json").read_text(encoding="utf-8"))

    assert halt_doc["status"] == "HALTED_ON_HARD_GATE_FAILURE"
    assert halt_doc["failed_stage"] == "Step1B_Gate0_Broadband_ZeroPoint"
    payload = halt_doc["diagnostic_payload"]
    assert payload["forwards_used_cumulative"] == 216
    assert payload["native_int00_forwards"] == 108
    assert payload["hook_int00_forwards"] == 108
    assert payload["native_vs_hook_parity"]["pass"] is True
    assert payload["native_vs_hook_parity"]["max_pred_abs_diff"] == 0.0
    assert payload["native_vs_hook_parity"]["max_hf15_abs_diff"] == 0.0
    assert payload["broadband_gate0"]["pass"] is False
    assert payload["broadband_gate0"]["joint_passing_configs"] == 6
    assert len(payload["per_config"]) == 18

    assert ledger["stream_id"] == 22201
    assert ledger["actual_total_model_forwards"] == 216
    assert ledger["actual_total_model_forwards"] <= MAX_BUDGET_FORWARDS
    assert ledger["blind_stream_22202_calls"] == 0
    assert ledger["neural_network_training_steps"] == 0
    assert ledger["db_write_operations"] == 0
    assert ledger["generator_retuning_attempts_after_gate0"] == 0

    # 5. Ensure no 22202 data file exists anywhere
    illegal_22202 = list(PHASE2_DEV_DIR.glob("*22202*"))
    assert not illegal_22202, f"Illegal 22202 files found: {illegal_22202}"

    print(
        "PHASE2_HALT_VERIFICATION_STATUS=PASS:",
        json.dumps(
            {
                "execution_state": "HALTED_AT_STEP1B_GATE0_AS_REQUIRED",
                "stream_id": 22201,
                "blind_22202_touched": False,
                "step0_signed_rotation_max_err_rad": rot_rep["max_signed_angle_err_rad"],
                "step1a_native_vs_hook_max_pred_diff": payload["native_vs_hook_parity"]["max_pred_abs_diff"],
                "step1b_gate0_joint_passing": f"{payload['broadband_gate0']['joint_passing_configs']}/18",
                "forwards_consumed": ledger["actual_total_model_forwards"],
                "forwards_cap": MAX_BUDGET_FORWARDS,
                "forwards_unspent_saved": MAX_BUDGET_FORWARDS - ledger["actual_total_model_forwards"],
                "halt_diagnostic_sha256": sha256_file(PHASE2_DEV_DIR / "HALT_FAILURE_DIAGNOSTIC.json"),
                "phase2_manifest_sha256": sha256_file(p2_man_p),
            }
        ),
    )


if __name__ == "__main__":
    main()
