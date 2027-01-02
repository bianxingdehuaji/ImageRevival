"""Read-only CPU static verification for ImageRevival v2.3 Phase I (Builder B / Master Verified).

Verifies protocol v1.2 CSV/JSON consistency, equal-chord float64 precision (both
formula and CSV nominal values), D60 invariance/direct computation, B3 (ALT1)
static design matrix rank/VIF, B2 rank/VIF, budget arithmetic, and frozen
historical geometry check.

Default invocation (`python -B -X utf8 Task4/PI_sLSSIM/v23b_verify_v1_2.py`) is
STRICTLY READ-ONLY and verifies `sha256_manifest.json` without modifying any
files. Pass `--write` explicitly only when regenerating verification artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records" / "v2_3_builder_b"
V22_MASTER_GEOM = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records" / "v2_2_master" / "geometry.json"


def compute_d60(k_cyc_hr: np.ndarray) -> float:
    """Fold atan2(ky, kx) into [0, 180) deg and return max |cyclic_gap - 60|."""
    ang = np.degrees(np.arctan2(k_cyc_hr[:, 0], k_cyc_hr[:, 1])) % 180.0
    ang = np.sort(ang)
    gaps = np.array([ang[1] - ang[0], ang[2] - ang[1], (ang[0] + 180.0) - ang[2]], dtype=np.float64)
    return float(np.max(np.abs(gaps - 60.0)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all(write_outputs: bool = False) -> dict:
    results: dict = {"status": "PASS", "checks": {}}

    # 1. CSV 35-row and 26-row alignment
    csv35_path = ARCHIVE_DIR / "interventions_v1_2_expanded_35.csv"
    csv26_path = ARCHIVE_DIR / "prediction_conditions_26.csv"
    with csv35_path.open("r", encoding="utf-8", newline="") as f:
        rows35 = list(csv.DictReader(f))
    with csv26_path.open("r", encoding="utf-8", newline="") as f:
        rows26 = list(csv.DictReader(f))

    ids35 = [r["cond_id"] for r in rows35]
    pred_ids_from_35 = [r["cond_id"] for r in rows35 if r["is_prediction_condition"] == "1"]
    ids26 = [r["cond_id"] for r in rows26]
    assert len(rows35) == 35, f"Expected 35 rows, got {len(rows35)}"
    assert len(set(ids35)) == 35, "Duplicate cond_id in 35-row table"
    assert len(rows26) == 26, f"Expected 26 prediction rows, got {len(rows26)}"
    assert pred_ids_from_35 == ids26, "Mismatch between 35-row prediction flag and 26-row table"
    results["checks"]["csv_alignment"] = {"n_total": 35, "n_pred": 26, "unique_ids": True, "exact_match": True}

    # 2. Equal-chord float64 precision check (both formula and CSV nominal string)
    k_base = np.array([[0.176, 0.0], [0.088, 0.15242047], [-0.088, 0.15242047]], dtype=np.float64)
    max_chord_err = 0.0
    for eta in (0.01, 0.02, 0.04):
        dtheta = 2.0 * math.asin(eta / 2.0)
        for d in range(3):
            r = float(np.linalg.norm(k_base[d]))
            chord = 2.0 * r * math.sin(dtheta / 2.0)
            err = abs(chord - eta * r)
            max_chord_err = max(max_chord_err, err)

    max_csv_nom_deg_err = 0.0
    for r in rows35:
        expr = r["formula_expr"]
        if "arcsin" in expr:
            eta = 0.01 if "0.005" in expr else 0.02
            sgn = -1.0 if expr.strip().startswith("-") else 1.0
            exact_deg = sgn * math.degrees(2.0 * math.asin(eta / 2.0))
            nom_deg = float(r["signed_value_nominal"])
            max_csv_nom_deg_err = max(max_csv_nom_deg_err, abs(nom_deg - exact_deg))

    assert max_chord_err < 1e-15, f"Equal-chord formula error too large: {max_chord_err}"
    assert max_csv_nom_deg_err < 1e-14, f"CSV nominal angle truncation error too large: {max_csv_nom_deg_err}"
    results["checks"]["equal_chord_float64"] = {
        "max_abs_err": max_chord_err,
        "max_csv_nominal_deg_err": max_csv_nom_deg_err,
        "pass": True,
    }

    # 3. D60 invariance & direct computation
    k_nonideal = np.array([[0.175, 0.010], [0.082, 0.156], [-0.095, 0.148]], dtype=np.float64)
    d60_orig = compute_d60(k_nonideal)
    rad = math.radians(27.3)
    rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    d60_rot = compute_d60(k_nonideal @ rot.T)
    d60_perm = compute_d60(k_nonideal[[2, 0, 1]])
    d60_neg = compute_d60(-k_nonideal)
    d60_scale = compute_d60(k_nonideal * 1.15)
    max_inv_err = max(
        abs(d60_rot - d60_orig),
        abs(d60_perm - d60_orig),
        abs(d60_neg - d60_orig),
        abs(d60_scale - d60_orig),
    )
    assert max_inv_err < 1e-12, f"D60 invariance error: {max_inv_err}"
    results["checks"]["d60_invariance"] = {
        "d60_nonideal_deg": round(d60_orig, 6),
        "max_inv_err_deg": max_inv_err,
        "pass": True,
    }

    # 4. B3 (ALT1 locked) & B2 static parameter design matrix rank & VIF check on 26 conditions
    X_b3 = []
    X_b2 = []
    type_code_map = {"radius": 0.0, "angle": 1.0, "phase": 2.0}
    for r in rows26:
        k_hat = k_base.copy()
        d_phi = np.zeros(3, dtype=np.float64)
        cid = r["cond_id"]
        ptype = r["perturbation_type"]
        val = float(r["signed_value_nominal"])
        if cid in ("INT-01a", "INT-01b"):
            sgn = 1.0 if val > 0 else -1.0
            ang = sgn * 2.0 * math.asin(0.01 / 2.0)
            rot_m = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
            k_hat[0] = k_hat[0] @ rot_m.T
        elif cid.startswith("INT-02"):
            d_idx = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2, "f": 2}[cid[-1]]
            sgn = 1.0 if val > 0 else -1.0
            ang = sgn * 2.0 * math.asin(0.02 / 2.0)
            rot_m = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
            k_hat[d_idx] = k_hat[d_idx] @ rot_m.T
        elif cid in ("INT-04a", "INT-04b"):
            k_hat[0] *= (1.0 + val / 100.0)
        elif cid.startswith("INT-05"):
            d_idx = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2, "f": 2}[cid[-1]]
            k_hat[d_idx] *= (1.0 + val / 100.0)
        elif cid in ("INT-07a", "INT-07b"):
            d_phi[0] = val
        elif cid in ("INT-09a", "INT-09b"):
            k_hat *= (1.0 + val / 100.0)
        elif cid in ("INT-10a", "INT-10b"):
            sgn = 1.0 if val > 0 else -1.0
            ang = sgn * 2.0 * math.asin(0.02 / 2.0)
            rot_m = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
            k_hat = k_hat @ rot_m.T
        elif cid in ("INT-11a", "INT-11b"):
            sgn = 1.0 if cid == "INT-11a" else -1.0
            k_hat[0] *= (1.0 + 0.02 * sgn)
            k_hat[1] *= (1.0 - 0.02 * sgn)
        elif cid in ("INT-12a", "INT-12b"):
            deg = 2.0 if cid == "INT-12a" else 4.0
            for d_idx, a_deg in ((0, deg), (1, -deg)):
                ang = math.radians(a_deg)
                rot_m = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
                k_hat[d_idx] = k_hat[d_idx] @ rot_m.T

        r_base = np.linalg.norm(k_base, axis=1)
        r_hat = np.linalg.norm(k_hat, axis=1)
        dr = r_hat - r_base
        dk = np.linalg.norm(k_hat - k_base, axis=1)
        dk_perp = np.sqrt(np.maximum(dk ** 2 - dr ** 2, 0.0))
        cross = k_base[:, 1] * k_hat[:, 0] - k_base[:, 0] * k_hat[:, 1]
        dot = np.sum(k_base * k_hat, axis=1)
        signed_dtheta = np.arctan2(cross, dot)
        d_phi_wrap = (d_phi + math.pi) % (2.0 * math.pi) - math.pi

        x1 = float(np.mean(dr))
        x2 = float(np.mean(np.abs(dr)))
        x3 = float(np.mean(dk_perp))
        x4 = float(np.std(dk, ddof=0))
        x5 = float(np.mean(1.0 - np.cos(d_phi_wrap)))
        x6 = float(np.mean(signed_dtheta))
        x7 = float(np.mean(np.sin(d_phi_wrap)))
        X_b3.append([x1, x2, x3, x4, x5, x6, x7])

        n_ax = float(r["n_perturbed_axes"])
        t_code = type_code_map[ptype]
        mag_norm = float(math.sqrt(float(np.sum(dk ** 2)) + float(np.sum((1.0 - np.cos(d_phi_wrap)) ** 2))))
        X_b2.append([n_ax, t_code, mag_norm])

    X_arr = np.array(X_b3, dtype=np.float64)
    X_std = (X_arr - X_arr.mean(axis=0)) / (X_arr.std(axis=0, ddof=1) + 1e-15)
    rank = int(np.linalg.matrix_rank(X_std))
    corr = np.corrcoef(X_std, rowvar=False)
    vifs = np.diag(np.linalg.inv(corr)).tolist()
    max_vif = float(max(vifs))
    assert rank == 7, f"B3 design matrix not full rank: {rank}"
    vif_ok = max_vif < 10.0
    assert vif_ok, f"B3 ALT1 max VIF exceeded 10.0: {max_vif}"
    results["checks"]["b3_static_rank_vif"] = {
        "variant": "ALT1_locked_signed_dtheta_and_sin_dphi",
        "rank": rank,
        "max_vif": round(max_vif, 4),
        "vifs": [round(v, 4) for v in vifs],
        "vif_lt_10": vif_ok,
        "pass": True,
    }

    Xb2_arr = np.array(X_b2, dtype=np.float64)
    Xb2_std = (Xb2_arr - Xb2_arr.mean(axis=0)) / (Xb2_arr.std(axis=0, ddof=1) + 1e-15)
    rank_b2 = int(np.linalg.matrix_rank(Xb2_std))
    vifs_b2 = np.diag(np.linalg.inv(np.corrcoef(Xb2_std, rowvar=False))).tolist()
    assert rank_b2 == 3 and max(vifs_b2) < 10.0
    results["checks"]["b2_static_rank_vif"] = {
        "rank": rank_b2,
        "max_vif": round(float(max(vifs_b2)), 4),
        "vifs": [round(v, 4) for v in vifs_b2],
        "pass": True,
    }

    # 5. Budget arithmetic check
    bud_path = ARCHIVE_DIR / "budget_v1_2.csv"
    with bud_path.open("r", encoding="utf-8", newline="") as f:
        bud_rows = {r["item_id"]: r for r in csv.DictReader(f)}
    dev_calls = int(bud_rows["BUD-01"]["model_forward_calls"])
    blind_calls = int(bud_rows["BUD-02"]["model_forward_calls"])
    gate0_calls = int(bud_rows["BUD-03"]["model_forward_calls"])
    assert dev_calls == 3780 and blind_calls == 3780 and (dev_calls + blind_calls) == 7560
    assert gate0_calls == 108
    results["checks"]["budget_arithmetic"] = {
        "tier1_dev": dev_calls,
        "tier1_blind": blind_calls,
        "tier1_cap_total": dev_calls + blind_calls,
        "gate0_extra_native_parity": gate0_calls,
        "int17_extra_calls": 0,
        "pass": True,
    }

    # 6. Protocol JSON consistency check
    proto_path = ARCHIVE_DIR / "prediction_protocol_v1_2.json"
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    assert proto["predictor_hierarchy_and_baselines"]["primary_sign_predictor"] == "L2"
    assert "ALT1" in proto["predictor_hierarchy_and_baselines"]["models"]["B3"]["definition"]
    assert proto["ood_and_thresholds"]["single_ood_distance"] == "standardized_euclidean"
    assert proto["ood_and_thresholds"]["applicable_levels"] == ["L1", "L2", "L3"]
    assert len(proto["family_m_mechanistic_confirmatory"]["items"]) == 4
    assert len(proto["family_p_prediction_confirmatory"]["items"]) == 4
    results["checks"]["protocol_json_consistency"] = {"pass": True}

    # 7. Read-only check against frozen v2_2_master/geometry.json (if present)
    if V22_MASTER_GEOM.exists():
        geom = json.loads(V22_MASTER_GEOM.read_text(encoding="utf-8"))
        results["checks"]["frozen_v22_geometry_present"] = {"exists": True, "n_keys": len(geom)}
    else:
        results["checks"]["frozen_v22_geometry_present"] = {"exists": False}

    out_ver = ARCHIVE_DIR / "verification_results_v1_2.json"
    manifest_path = ARCHIVE_DIR / "sha256_manifest.json"

    if write_outputs:
        out_ver.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest_files = sorted(
            [
                PROJECT_ROOT / "report" / "2026-12-30_v2_3_B_E2_protocol_v1_2.md",
                PROJECT_ROOT / "log" / "2026-12-30_Task4_v2_3_builder_b_phase1.md",
                PROJECT_ROOT / "Task4" / "PI_sLSSIM" / "v23b_verify_v1_2.py",
                *[p for p in ARCHIVE_DIR.iterdir() if p.is_file() and p.name != "sha256_manifest.json"],
            ],
            key=lambda p: str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        )
        manifest = {
            str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p)
            for p in manifest_files
            if p.exists()
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        # Strictly read-only manifest verification
        assert manifest_path.exists(), "sha256_manifest.json missing"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = [
            rel for rel, exp in manifest.items()
            if not (PROJECT_ROOT / rel).exists() or sha256_file(PROJECT_ROOT / rel) != exp
        ]
        assert not mismatches, f"SHA-256 manifest mismatch on: {mismatches}"
        results["checks"]["sha256_manifest_readonly"] = {"n_files": len(manifest), "pass": True}

    print(f"VERIFICATION_STATUS={results['status']}:", json.dumps(results["checks"], ensure_ascii=False))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify ImageRevival v2.3 E2 protocol v1.2 (read-only by default).")
    parser.add_argument("--write", action="store_true", help="Regenerate verification_results_v1_2.json and sha256_manifest.json")
    args = parser.parse_args()
    verify_all(write_outputs=args.write)
