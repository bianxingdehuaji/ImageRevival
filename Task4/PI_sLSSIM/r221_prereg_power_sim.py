"""Monte Carlo precision, coverage, and power simulation for R221 E1-E3 preregistration.

Aligns strictly with the shared precision & resource threshold section in
`report/2026-12-28_R221_E1_E3_preregistration_draft.md`:
- Nested hierarchy per stratum (device or structure): B batches x m=4 ROIs.
- Standardized total single-ROI paired-effect variance sigma^2 = 1:
  batch variance sigma_b^2 = rho, within-batch ROI variance sigma_w^2 = 1 - rho,
  with rho in {0.10, 0.30, 0.60}.
- Independent ROI dropout p_drop = 0.10; batches with all 4 ROIs missing are
  dropped without imputation; tracks effective batch count B_eff >= 12.
- Three drift/tail scenarios:
  1) no_drift: u_b ~ N(0, rho), d_b = 0
  2) linear_drift: u_b ~ N(0, rho), d_b linearly spans [-0.50, +0.50] sigma across B batches
  3) heavy_tail_drift: u_b ~ sqrt(rho * 3 / 5) * t_5 + 10% batch outlier N(0, 0.50^2)
- Analysis: equal-weight mean of valid ROIs within each valid batch; equal-weight
  mean and sample SD across valid batches; two-sided Bonferroni simultaneous
  t-intervals at FWER alpha = 0.05 for family size M in {6, 5}.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_DIR = (
    PROJECT_ROOT
    / "output"
    / "Task4"
    / "PI_sLSSIM"
    / "archive_records"
    / "r221_power_sim"
)

RHOS = (0.10, 0.30, 0.60)
DRAFT_B_MAP = {0.10: 13, 0.30: 19, 0.60: 28}
FAMILY_SIZES = (6, 5)
DRIFT_SCENARIOS = ("no_drift", "linear_drift", "heavy_tail_drift")
EFFECT_SIZES = (0.50, 0.75, 1.00, 1.25)
MARGINS = (0.00, 0.25)

M_ROI = 4
P_DROP_ROI = 0.10
TARGET_HALF_WIDTH = 0.50
ALPHA_FWER = 0.05
MIN_VALID_BATCHES = 12
DRAFT_MAX_B = 28


def draft_coarse_b(rho: float, m: int = M_ROI, h: float = TARGET_HALF_WIDTH, retain: float = 1.0 - P_DROP_ROI) -> int:
    """Draft coarse formula: ceil[9 * (1 + (m - 1) * rho) / (m * h^2 * retain)]."""
    return int(math.ceil(9.0 * (1.0 + (m - 1) * rho) / (m * (h ** 2) * retain)))


def simulate_batch_stats(
    rng: np.random.Generator,
    n_sim: int,
    max_family_m: int,
    b_batches: int,
    rho: float,
    drift_scenario: str,
    p_batch_drop: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (mean_hat, se, b_eff) of shape (n_sim, max_family_m).

    Uses exact sufficient statistics for within-batch i.i.d. Normal ROI noise:
    given m_b valid ROIs out of M_ROI=4 (Binomial(4, 1 - p_drop)), the mean of
    valid ROI errors is exactly N(0, (1 - rho) / m_b).
    """
    sigma_b = np.float32(math.sqrt(rho))
    sigma_w = np.float32(math.sqrt(1.0 - rho))
    shape = (n_sim, max_family_m, b_batches)

    # Batch random effects + drift
    if drift_scenario == "no_drift":
        batch_signal = rng.standard_normal(shape, dtype=np.float32) * sigma_b
    elif drift_scenario == "linear_drift":
        u_b = rng.standard_normal(shape, dtype=np.float32) * sigma_b
        lin = np.linspace(-0.50, 0.50, b_batches, dtype=np.float32)
        batch_signal = u_b + lin[None, None, :]
    elif drift_scenario == "heavy_tail_drift":
        t5 = rng.standard_t(df=5.0, size=shape).astype(np.float32)
        u_b = t5 * np.float32(math.sqrt(rho * 3.0 / 5.0))
        contam_mask = rng.random(shape, dtype=np.float32) < np.float32(0.10)
        contam_shift = rng.standard_normal(shape, dtype=np.float32) * np.float32(0.50)
        batch_signal = u_b + np.where(contam_mask, contam_shift, np.float32(0.0))
    else:
        raise ValueError(f"Unknown drift scenario: {drift_scenario}")

    # Number of valid ROIs per batch: exact Binomial(4, 0.90) via CDF thresholds
    # P(k=0)=0.0001, P(k<=1)=0.0037, P(k<=2)=0.0523, P(k<=3)=0.3439, P(k<=4)=1.0
    u_drop = rng.random(shape, dtype=np.float32)
    n_valid_roi = (
        (u_drop >= np.float32(0.0001)).astype(np.int8)
        + (u_drop >= np.float32(0.0037)).astype(np.int8)
        + (u_drop >= np.float32(0.0523)).astype(np.int8)
        + (u_drop >= np.float32(0.3439)).astype(np.int8)
    )
    if p_batch_drop > 0.0:
        batch_keep = rng.random(shape, dtype=np.float32) >= np.float32(p_batch_drop)
        n_valid_roi = np.where(batch_keep, n_valid_roi, np.int8(0))

    batch_valid = n_valid_roi > 0
    inv_sqrt_m = np.array([0.0, 1.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(3.0), 0.5], dtype=np.float32)
    e_bar = rng.standard_normal(shape, dtype=np.float32) * (sigma_w * inv_sqrt_m[n_valid_roi])
    batch_means = np.where(batch_valid, batch_signal + e_bar, np.float32(0.0)).astype(np.float64)

    # Equal-weight mean & sample SD across valid batches (float64 accumulation)
    b_eff = batch_valid.sum(axis=-1).astype(np.int32)  # (n_sim, max_family_m)
    valid_est = b_eff >= 2
    df = np.maximum(b_eff - 1, 1)

    mean_hat = np.divide(
        batch_means.sum(axis=-1),
        b_eff,
        out=np.zeros((n_sim, max_family_m), dtype=np.float64),
        where=b_eff > 0,
    )

    diff_sq = np.where(batch_valid, (batch_means - mean_hat[..., None]) ** 2, 0.0)
    s2_batch = np.divide(
        diff_sq.sum(axis=-1),
        df,
        out=np.full((n_sim, max_family_m), np.nan, dtype=np.float64),
        where=valid_est,
    )
    se = np.sqrt(
        np.divide(
            s2_batch,
            b_eff,
            out=np.full((n_sim, max_family_m), np.nan, dtype=np.float64),
            where=valid_est,
        )
    )
    return mean_hat, se, b_eff


def evaluate_family_metrics(
    mean_hat: np.ndarray,
    se: np.ndarray,
    b_eff: np.ndarray,
    family_m: int,
    b_batches: int,
    rho: float,
    drift_scenario: str,
    p_batch_drop: float = 0.0,
) -> dict[str, Any]:
    """Compute Bonferroni t-CI coverage, half-width, and power for family_m endpoints."""
    mh = mean_hat[:, :family_m]
    se_m = se[:, :family_m]
    be = b_eff[:, :family_m]

    valid_est = be >= 2
    df = np.maximum(be - 1, 1)

    alpha_adj = ALPHA_FWER / family_m
    t_table = np.zeros(b_batches, dtype=np.float64)
    t_table[1:] = stats.t.ppf(1.0 - alpha_adj / 2.0, df=np.arange(1, b_batches))
    t_crit = t_table[df]

    half_width = np.where(valid_est, t_crit * se_m, np.inf)

    covered_per_ep = np.abs(mh) <= half_width
    cov_single = float(np.mean(covered_per_ep))
    cov_simultaneous = float(np.mean(np.all(covered_per_ep, axis=-1)))

    finite_hw = half_width[np.isfinite(half_width)]
    hw_mean = float(np.mean(finite_hw))
    hw_median = float(np.median(finite_hw))
    hw_p80 = float(np.percentile(finite_hw, 80))
    hw_p90 = float(np.percentile(finite_hw, 90))
    hw_pass_rate = float(np.mean(half_width <= TARGET_HALF_WIDTH))

    p_beff_ge12_single = float(np.mean(be >= MIN_VALID_BATCHES))
    p_beff_lt12_single = float(np.mean(be < MIN_VALID_BATCHES))
    p_beff_ge12_all_m = float(np.mean(np.all(be >= MIN_VALID_BATCHES, axis=-1)))
    mean_b_eff = float(np.mean(be))

    power_grid: dict[str, dict[str, float]] = {}
    for delta in MARGINS:
        for mu in EFFECT_SIZES:
            rejected = (mh + mu - half_width) > delta
            key = f"mu{mu:.2f}_d{delta:.2f}"
            power_grid[key] = {
                "single": float(np.mean(rejected)),
                "all_m": float(np.mean(np.all(rejected, axis=-1))),
            }

    return {
        "family_m": family_m,
        "rho": rho,
        "drift_scenario": drift_scenario,
        "b_batches": b_batches,
        "p_batch_drop": p_batch_drop,
        "nominal_df": b_batches - 1,
        "nominal_t_crit": float(t_table[b_batches - 1]),
        "mean_b_eff": mean_b_eff,
        "p_beff_ge12_single": p_beff_ge12_single,
        "p_beff_lt12_single": p_beff_lt12_single,
        "p_beff_ge12_all_m": p_beff_ge12_all_m,
        "cov_single": cov_single,
        "cov_simultaneous": cov_simultaneous,
        "hw_mean": hw_mean,
        "hw_median": hw_median,
        "hw_p80": hw_p80,
        "hw_p90": hw_p90,
        "hw_pass_rate": hw_pass_rate,
        "exceeds_draft_max_b": bool(b_batches > DRAFT_MAX_B),
        "power": power_grid,
    }


def first_b_meeting(records: list[dict[str, Any]], predicate) -> int | None:
    """Return smallest b_batches in sorted records satisfying predicate, else None."""
    for rec in records:
        if predicate(rec):
            return int(rec["b_batches"])
    return None


def build_recommendations(
    grid_records: dict[tuple[int, float, str], list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Find minimum integer B meeting precision, valid-batch, and power thresholds."""
    recs: list[dict[str, Any]] = []
    for family_m in FAMILY_SIZES:
        for rho in RHOS:
            for drift in DRIFT_SCENARIOS:
                rows = sorted(
                    grid_records[(family_m, rho, drift)],
                    key=lambda r: r["b_batches"],
                )
                b_beff99 = first_b_meeting(
                    rows, lambda r: r["p_beff_ge12_single"] >= 0.99
                )
                b_hw_mean = first_b_meeting(
                    rows,
                    lambda r: r["p_beff_ge12_single"] >= 0.99
                    and r["hw_mean"] <= TARGET_HALF_WIDTH,
                )
                b_hw_p80 = first_b_meeting(
                    rows,
                    lambda r: r["p_beff_ge12_single"] >= 0.99
                    and r["hw_pass_rate"] >= 0.80,
                )

                power_b_single: dict[str, int | None] = {}
                power_b_all_m: dict[str, int | None] = {}
                for delta in MARGINS:
                    for mu in EFFECT_SIZES:
                        key = f"mu{mu:.2f}_d{delta:.2f}"
                        power_b_single[key] = first_b_meeting(
                            rows,
                            lambda r, k=key: r["p_beff_ge12_single"] >= 0.99
                            and r["power"][k]["single"] >= 0.80,
                        )
                        power_b_all_m[key] = first_b_meeting(
                            rows,
                            lambda r, k=key: r["p_beff_ge12_single"] >= 0.99
                            and r["power"][k]["all_m"] >= 0.80,
                        )

                # Combined precision + 80% single-endpoint power at mu=0.75, delta=0.00
                b_prec_mean_and_pow075 = first_b_meeting(
                    rows,
                    lambda r: r["p_beff_ge12_single"] >= 0.99
                    and r["hw_mean"] <= TARGET_HALF_WIDTH
                    and r["power"]["mu0.75_d0.00"]["single"] >= 0.80,
                )
                b_prec_p80_and_pow075 = first_b_meeting(
                    rows,
                    lambda r: r["p_beff_ge12_single"] >= 0.99
                    and r["hw_pass_rate"] >= 0.80
                    and r["power"]["mu0.75_d0.00"]["single"] >= 0.80,
                )

                recs.append(
                    {
                        "family_m": family_m,
                        "rho": rho,
                        "drift_scenario": drift,
                        "draft_b": DRAFT_B_MAP[rho],
                        "b_beff_ge12_99pct": b_beff99,
                        "b_hw_mean_le_050": b_hw_mean,
                        "b_hw_p80_le_050": b_hw_p80,
                        "b_hw_mean_exceeds_28": (
                            b_hw_mean is None or b_hw_mean > DRAFT_MAX_B
                        ),
                        "b_hw_p80_exceeds_28": (
                            b_hw_p80 is None or b_hw_p80 > DRAFT_MAX_B
                        ),
                        "b_prec_mean_and_pow_mu075_d0": b_prec_mean_and_pow075,
                        "b_prec_p80_and_pow_mu075_d0": b_prec_p80_and_pow075,
                        "b_power80_single": power_b_single,
                        "b_power80_all_m": power_b_all_m,
                    }
                )
    return recs


def write_summary_csv(
    csv_path: Path,
    draft_eval_rows: list[dict[str, Any]],
    recommendations: list[dict[str, Any]],
) -> None:
    """Write clean scenario comparison table covering draft B and recommended B."""
    rec_lookup = {
        (r["family_m"], r["rho"], r["drift_scenario"]): r for r in recommendations
    }

    fieldnames = [
        "family_m",
        "rho",
        "drift_scenario",
        "draft_b",
        "nominal_t_crit",
        "mean_b_eff",
        "p_beff_ge12_single",
        "cov_single",
        "cov_simultaneous",
        "hw_mean",
        "hw_p80",
        "hw_p90",
        "hw_pass_rate_le_050",
        "pow_single_mu050_d000",
        "pow_single_mu075_d000",
        "pow_single_mu100_d000",
        "pow_single_mu125_d000",
        "pow_allm_mu075_d000",
        "pow_allm_mu100_d000",
        "pow_single_mu075_d025",
        "pow_single_mu100_d025",
        "pow_allm_mu100_d025",
        "b_rec_hw_mean_le_050",
        "b_rec_hw_p80_le_050",
        "b_rec_pow80_single_mu075_d000",
        "b_rec_pow80_allm_mu075_d000",
        "b_rec_pow80_single_mu100_d025",
        "triggers_pilot_cap28_hw_mean",
        "triggers_pilot_cap28_hw_p80",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in draft_eval_rows:
            rec = rec_lookup[(row["family_m"], row["rho"], row["drift_scenario"])]
            p = row["power"]
            writer.writerow(
                {
                    "family_m": row["family_m"],
                    "rho": f"{row['rho']:.2f}",
                    "drift_scenario": row["drift_scenario"],
                    "draft_b": row["b_batches"],
                    "nominal_t_crit": f"{row['nominal_t_crit']:.4f}",
                    "mean_b_eff": f"{row['mean_b_eff']:.4f}",
                    "p_beff_ge12_single": f"{row['p_beff_ge12_single']:.6f}",
                    "cov_single": f"{row['cov_single']:.4f}",
                    "cov_simultaneous": f"{row['cov_simultaneous']:.4f}",
                    "hw_mean": f"{row['hw_mean']:.4f}",
                    "hw_p80": f"{row['hw_p80']:.4f}",
                    "hw_p90": f"{row['hw_p90']:.4f}",
                    "hw_pass_rate_le_050": f"{row['hw_pass_rate']:.4f}",
                    "pow_single_mu050_d000": f"{p['mu0.50_d0.00']['single']:.4f}",
                    "pow_single_mu075_d000": f"{p['mu0.75_d0.00']['single']:.4f}",
                    "pow_single_mu100_d000": f"{p['mu1.00_d0.00']['single']:.4f}",
                    "pow_single_mu125_d000": f"{p['mu1.25_d0.00']['single']:.4f}",
                    "pow_allm_mu075_d000": f"{p['mu0.75_d0.00']['all_m']:.4f}",
                    "pow_allm_mu100_d000": f"{p['mu1.00_d0.00']['all_m']:.4f}",
                    "pow_single_mu075_d025": f"{p['mu0.75_d0.25']['single']:.4f}",
                    "pow_single_mu100_d025": f"{p['mu1.00_d0.25']['single']:.4f}",
                    "pow_allm_mu100_d025": f"{p['mu1.00_d0.25']['all_m']:.4f}",
                    "b_rec_hw_mean_le_050": (
                        rec["b_hw_mean_le_050"]
                        if rec["b_hw_mean_le_050"] is not None
                        else ">max_b"
                    ),
                    "b_rec_hw_p80_le_050": (
                        rec["b_hw_p80_le_050"]
                        if rec["b_hw_p80_le_050"] is not None
                        else ">max_b"
                    ),
                    "b_rec_pow80_single_mu075_d000": (
                        rec["b_power80_single"]["mu0.75_d0.00"]
                        if rec["b_power80_single"]["mu0.75_d0.00"] is not None
                        else ">max_b"
                    ),
                    "b_rec_pow80_allm_mu075_d000": (
                        rec["b_power80_all_m"]["mu0.75_d0.00"]
                        if rec["b_power80_all_m"]["mu0.75_d0.00"] is not None
                        else ">max_b"
                    ),
                    "b_rec_pow80_single_mu100_d025": (
                        rec["b_power80_single"]["mu1.00_d0.25"]
                        if rec["b_power80_single"]["mu1.00_d0.25"] is not None
                        else ">max_b"
                    ),
                    "triggers_pilot_cap28_hw_mean": str(rec["b_hw_mean_exceeds_28"]),
                    "triggers_pilot_cap28_hw_p80": str(rec["b_hw_p80_exceeds_28"]),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="R221 E1-E3 shared precision threshold Monte Carlo simulation."
    )
    parser.add_argument("--n-sim", type=int, default=5000, help="Monte Carlo replicates per cell.")
    parser.add_argument("--seed", type=int, default=22100, help="Master RNG seed.")
    parser.add_argument("--min-b", type=int, default=12, help="Minimum B in grid search.")
    parser.add_argument("--max-b", type=int, default=60, help="Maximum B in grid search.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    # Verify draft coarse formula matches 13 / 19 / 28
    coarse_check = {str(rho): draft_coarse_b(rho) for rho in RHOS}

    # Exact integer grid [min_b, max_b] (step 1)
    b_grid = list(range(args.min_b, args.max_b + 1))
    max_family_m = max(FAMILY_SIZES)

    grid_records: dict[tuple[int, float, str], list[dict[str, Any]]] = {
        (m, rho, drift): []
        for m in FAMILY_SIZES
        for rho in RHOS
        for drift in DRIFT_SCENARIOS
    }
    draft_eval_map: dict[tuple[int, float, str], dict[str, Any]] = {}

    for rho in RHOS:
        for drift in DRIFT_SCENARIOS:
            for b_val in b_grid:
                mean_hat, se, b_eff = simulate_batch_stats(
                    rng=rng,
                    n_sim=args.n_sim,
                    max_family_m=max_family_m,
                    b_batches=b_val,
                    rho=rho,
                    drift_scenario=drift,
                    p_batch_drop=0.0,
                )
                for family_m in FAMILY_SIZES:
                    res = evaluate_family_metrics(
                        mean_hat=mean_hat,
                        se=se,
                        b_eff=b_eff,
                        family_m=family_m,
                        b_batches=b_val,
                        rho=rho,
                        drift_scenario=drift,
                        p_batch_drop=0.0,
                    )
                    grid_records[(family_m, rho, drift)].append(res)
                    if b_val == DRAFT_B_MAP[rho]:
                        draft_eval_map[(family_m, rho, drift)] = res

    draft_eval_rows = [
        draft_eval_map[(m, rho, drift)]
        for m in FAMILY_SIZES
        for rho in RHOS
        for drift in DRIFT_SCENARIOS
    ]

    recommendations = build_recommendations(grid_records)

    # Sensitivity check: whole-batch QC attrition (5% and 10%) on B_eff >= 12 risk
    batch_drop_sensitivity: list[dict[str, Any]] = []
    for p_bdrop in (0.05, 0.10):
        for b_val in (12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24, 28):
            mean_hat, se, b_eff = simulate_batch_stats(
                rng=rng,
                n_sim=args.n_sim,
                max_family_m=6,
                b_batches=b_val,
                rho=0.10,
                drift_scenario="no_drift",
                p_batch_drop=p_bdrop,
            )
            res = evaluate_family_metrics(
                mean_hat=mean_hat,
                se=se,
                b_eff=b_eff,
                family_m=6,
                b_batches=b_val,
                rho=0.10,
                drift_scenario="no_drift",
                p_batch_drop=p_bdrop,
            )
            batch_drop_sensitivity.append(
                {
                    "p_batch_drop": p_bdrop,
                    "b_batches": b_val,
                    "mean_b_eff": res["mean_b_eff"],
                    "p_beff_ge12_single": res["p_beff_ge12_single"],
                    "p_beff_lt12_single": res["p_beff_lt12_single"],
                    "p_beff_ge12_all_m6": res["p_beff_ge12_all_m"],
                    "hw_mean_rho010_m6": res["hw_mean"],
                }
            )

    elapsed_sec = time.perf_counter() - t0

    # Serialize full results JSON
    payload = {
        "metadata": {
            "script": "Task4/PI_sLSSIM/r221_prereg_power_sim.py",
            "seed": args.seed,
            "n_sim": args.n_sim,
            "elapsed_sec": round(elapsed_sec, 3),
            "m_roi": M_ROI,
            "p_drop_roi": P_DROP_ROI,
            "target_half_width_sigma": TARGET_HALF_WIDTH,
            "alpha_fwer": ALPHA_FWER,
            "min_valid_batches": MIN_VALID_BATCHES,
            "draft_max_b": DRAFT_MAX_B,
            "draft_coarse_b_check": coarse_check,
            "b_grid": b_grid,
            "rhos": list(RHOS),
            "family_sizes": list(FAMILY_SIZES),
            "drift_scenarios": {
                "no_drift": "u_b ~ N(0, rho), d_b = 0",
                "linear_drift": "u_b ~ N(0, rho), d_b = linspace(-0.50, +0.50, B) sigma",
                "heavy_tail_drift": "u_b ~ sqrt(rho * 3/5) * t_5 + 10% batch outlier N(0, 0.50^2)",
            },
            "effect_sizes_sigma": list(EFFECT_SIZES),
            "margins_sigma": list(MARGINS),
            "family_independence_note": (
                "Simultaneous coverage and all-M conjunction power assume M independent "
                "endpoints (conservative Bonferroni benchmark)."
            ),
        },
        "draft_b_evaluation": draft_eval_rows,
        "recommendations": recommendations,
        "batch_drop_sensitivity": batch_drop_sensitivity,
        "full_grid": {
            f"M{m}_rho{rho:.2f}_{drift}": rows
            for (m, rho, drift), rows in grid_records.items()
        },
    }

    json_path = ARCHIVE_DIR / "power_sim_results.json"
    csv_path = ARCHIVE_DIR / "power_sim_summary.csv"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    write_summary_csv(csv_path, draft_eval_rows, recommendations)

    print(
        f"[OK] R221 power simulation completed in {elapsed_sec:.2f}s "
        f"(n_sim={args.n_sim}, seed={args.seed}, grid_len={len(b_grid)})"
    )
    print(f"  JSON: {json_path.relative_to(PROJECT_ROOT)}")
    print(f"  CSV : {csv_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
