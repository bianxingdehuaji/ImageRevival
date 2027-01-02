"""v2.2 Builder B / Self-Examiner: Automated read-only verification of E2 protocol & archive consistency."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AR_E2 = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records" / "v2_2_e2"
SIM_DB_SHA = "1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643"
EXP_DB_SHA = "d0e7fec24ef81627486123cd343c7d21e65d31b6adc19ffd0c8db25f95b0764a"

REQUIRED_FILES = (
    "INDEX.md",
    "historical_evidence.json",
    "literature_matrix.md",
    "mechanism_hypotheses.md",
    "proposed_interventions.csv",
    "prediction_protocol.json",
    "preregistration_draft.md",
    "budget.csv",
    "dependency_check.json",
    "decision.md",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    # 1. File presence & non-empty check
    for fn in REQUIRED_FILES:
        p = AR_E2 / fn
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty archive file: {p}"
    for doc in (
        PROJECT_ROOT / "log" / "2026-12-30_Task4_v2_2_e2_design.md",
        PROJECT_ROOT / "report" / "2026-12-30_v2_2_E2_protocol.md",
    ):
        assert doc.exists() and doc.stat().st_size > 0, f"Missing formal document: {doc}"

    # 2. Frozen DB SHA-256 check
    assert sha256_file(PROJECT_ROOT / "db" / "sim_experiments.db") == SIM_DB_SHA, "SIM DB hash drift!"
    assert sha256_file(PROJECT_ROOT / "db" / "experiments.db") == EXP_DB_SHA, "Task2 DB hash drift!"

    # 3. Intervention count & budget arithmetic closure check
    with (AR_E2 / "proposed_interventions.csv").open("r", encoding="utf-8") as f:
        int_rows = list(csv.DictReader(f))
    t1_cond = sum(int(r["n_runs_per_config"]) for r in int_rows if int(r["tier1_min"]) == 1)
    t2_cond = sum(int(r["n_runs_per_config"]) for r in int_rows if int(r["tier2_bal"]) == 1)
    assert t1_cond == 35, f"Expected Tier 1 conditions = 35, got {t1_cond}"
    assert t2_cond == 43, f"Expected Tier 2 conditions = 43, got {t2_cond}"
    assert 36 * t1_cond * 6 == 7560
    assert 84 * t2_cond * 11 == 39732
    assert 39732 + (128 * 2 * 6) == 41268

    with (AR_E2 / "budget.csv").open("r", encoding="utf-8") as f:
        b_rows = {r["tier"]: r for r in csv.DictReader(f)}
    assert "7560" in b_rows["Tier_1"]["total_model_fov_runs"]
    assert "39732" in b_rows["Tier_2"]["total_model_fov_runs"]
    assert "41268" in b_rows["Tier_3"]["total_model_fov_runs"]

    # 4. Machine-precision chord-matching formula check across all 3 canonical axes
    k_vecs = np.array(
        [[176.0 / 1004.0, 16.0 / 1004.0], [102.0 / 1004.0, -144.0 / 1004.0], [-75.0 / 1004.0, -160.0 / 1004.0]],
        dtype=np.float64,
    )
    for eta in (0.01, 0.02, 0.04):
        theta = 2.0 * math.asin(eta / 2.0)
        rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
        for d in range(3):
            dk_rad = np.linalg.norm(k_vecs[d] * (1.0 + eta) - k_vecs[d])
            dk_tan = np.linalg.norm(k_vecs[d] @ rot - k_vecs[d])
            assert abs(dk_rad - dk_tan) < 1e-16, f"Chord mismatch at d={d}, eta={eta}: {abs(dk_rad - dk_tan)}"

    # 5. Historical evidence JSON anchor & schema verification
    he = json.loads((AR_E2 / "historical_evidence.json").read_text(encoding="utf-8"))
    proto = json.loads((AR_E2 / "prediction_protocol.json").read_text(encoding="utf-8"))
    dep = json.loads((AR_E2 / "dependency_check.json").read_text(encoding="utf-8"))
    assert proto["status"] == "DESIGN_ONLY_NOT_EXECUTED"
    assert dep["frozen_db_check"]["sim_experiments_db_sha256"] == SIM_DB_SHA

    c20 = he["real_archives"]["split_summaries"]["C20"]
    assert abs(c20["I_aniso_two_hc_hf15"]["mean"] - (-0.078956716)) < 1e-8
    assert abs(c20["I_mw_two_ht_hf15"]["mean"] - (-0.028862770)) < 1e-8
    st = he["real_archives"]["c20_intrinsic_60deg_stratification"]
    assert st["threshold_free_gap_deg"] == [0.3113, 6.6921]
    assert st["mismatch_vs_ccps_template_lock"] == 0
    assert st["locked"]["n"] == 17 and st["locked"]["pos_to_neg_hf15"] == 17 and st["locked"]["I_pos_count"] == 0
    assert st["unlocked"]["n"] == 27 and st["unlocked"]["I_pos_count"] == 8
    assert abs(he["c54_simulation"]["mean_base_k_mag_cyc_hr"] - 0.17592863) < 1e-7
    assert abs(he["c54_simulation"]["regimes"]["p900_m08"]["two_base_floor_effect_mean"] - (-0.05968)) < 1e-4

    print("ALL E2 SELF-EXAMINER PROTOCOL & ARCHIVE CHECKS PASSED (0 ERRORS).")
    print(f"  Tier 1 exact conditions = {t1_cond} -> 7,560 model-FOV runs")
    print(f"  Tier 2 exact conditions = {t2_cond} -> 39,732 model-FOV runs")
    print(f"  Tier 3 total runs       = 41,268 (BLOCKED on E1-GAP-01..06)")
    print(f"  Chord-match max error   < 1e-16 across all 3 axes")


if __name__ == "__main__":
    main()
