"""ImageRevival v2.3 Phase II (Dev Stream 22201 ONLY) — Core Expansion, Hooks & Broadband Generator.

STRICT ISOLATION & COMPLIANCE:
  - ONLY Dev Stream 22201 is permitted. Stream 22202 is strictly prohibited and rejected via runtime assertion.
  - Zero neural network training, zero DB writes, zero modification to run_c27_biosr4.py,
    run_c32_suite.py, v2_3_builder_b/, v2_3_reviewer_121/, shared indexes, or Manuscript/.
  - Uses Reviewer v1.2.1 CSV tables (`v2_3_reviewer_121/`) and corrected signed rotation
    formula on (ky, kx):
      For theta = atan2(ky, kx) and signed increment alpha (rad):
        ky' = ky * cos(alpha) + kx * sin(alpha)
        kx' = kx * cos(alpha) - ky * sin(alpha)
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

PROJECT_ROOT = Path(__file__).resolve().parents[2]
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task3.sim_physics import build_circular_otf, fourier_upsample_2x
from Task4.PI_sLSSIM.c25_demod_stem import _blind_estimate_direction
from Task4.PI_sLSSIM.pi_slssim_model import align_raw_stack_to_size
from Task4.PI_sLSSIM.run_c27_biosr4 import norm_raw_01
from Task4.PI_sLSSIM.run_c31_broadnet import _gentle_equalize_minmax

REVIEWER_121_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records" / "v2_3_reviewer_121"
BUILDER_B_P1_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records" / "v2_3_builder_b"
PHASE2_DEV_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records" / "v2_3_phase2_dev"

ALLOWED_DEV_STREAM = 22201


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_frozen_generator_config() -> dict[str, Any]:
    cfg_path = PHASE2_DEV_DIR / "generator_config_22201.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if int(cfg["stream_id"]) != ALLOWED_DEV_STREAM:
        raise RuntimeError(f"Illegal stream_id in generator config: {cfg['stream_id']}")
    return cfg


def get_k_ref_cyc_hr(cfg: dict[str, Any] | None = None) -> np.ndarray:
    if cfg is None:
        cfg = load_frozen_generator_config()
    nums = np.asarray(cfg["grid_and_optics"]["k_ref_rational_numerators_over_1004"], dtype=np.float64)
    k_ref = nums / 1004.0
    assert k_ref.shape == (3, 2)
    return k_ref


def compute_d60(k_cyc_hr: np.ndarray) -> float:
    """Fold atan2(ky, kx) into [0, 180) deg, sort 3 angles, return max |gap - 60.0| deg."""
    k = np.asarray(k_cyc_hr, dtype=np.float64)
    assert k.shape == (3, 2)
    ang = np.degrees(np.arctan2(k[:, 0], k[:, 1])) % 180.0
    ang = np.sort(ang)
    gaps = np.array([ang[1] - ang[0], ang[2] - ang[1], (ang[0] + 180.0) - ang[2]], dtype=np.float64)
    return float(np.max(np.abs(gaps - 60.0)))


def rotate_ky_kx(ky_kx: np.ndarray, alpha_rad: float | np.ndarray, *, _neg_control_invert_sign: bool = False) -> np.ndarray:
    """Signed rotation of (ky, kx) wavevector(s) in float64.

    For theta = atan2(ky, kx) and signed increment alpha (rad):
      ky' = ky * cos(alpha) + kx * sin(alpha)
      kx' = kx * cos(alpha) - ky * sin(alpha)

    `_neg_control_invert_sign=True` is ONLY used by the mandatory static negative control
    in Step 0/1 to assert that the gate test catches a deliberately inverted rotation sign.
    """
    arr = np.asarray(ky_kx, dtype=np.float64)
    eff_alpha = -np.asarray(alpha_rad, dtype=np.float64) if _neg_control_invert_sign else np.asarray(alpha_rad, dtype=np.float64)
    c = np.cos(eff_alpha)
    s = np.sin(eff_alpha)
    if arr.ndim == 1:
        assert arr.shape == (2,)
        ky, kx = float(arr[0]), float(arr[1])
        ca, sa = float(c), float(s)
        return np.array([ky * ca + kx * sa, kx * ca - ky * sa], dtype=np.float64)
    assert arr.ndim == 2 and arr.shape[1] == 2
    ky = arr[:, 0]
    kx = arr[:, 1]
    return np.column_stack([ky * c + kx * s, kx * c - ky * s]).astype(np.float64)


def load_reviewer_121_csvs() -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Load the two corrected v1.2.1 CSVs and return rows + strict column-width report."""
    p35 = REVIEWER_121_DIR / "interventions_v1_2_expanded_35.csv"
    p26 = REVIEWER_121_DIR / "prediction_conditions_26.csv"
    width_report: dict[str, Any] = {}

    for label, p in (("csv35", p35), ("csv26", p26)):
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            raw_rows = list(csv.reader(f))
        header_len = len(raw_rows[0])
        row_lengths = [len(r) for r in raw_rows[1:]]
        uniform = all(L == header_len for L in row_lengths)
        if not uniform:
            raise AssertionError(f"Non-uniform CSV column width in {p.name}: expected {header_len}, got {set(row_lengths)}")
        width_report[label] = {
            "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha256": sha256_file(p),
            "header_columns": header_len,
            "n_data_rows": len(raw_rows) - 1,
            "min_row_width": min(row_lengths),
            "max_row_width": max(row_lengths),
            "uniform_width_pass": uniform,
        }

    with p35.open("r", encoding="utf-8-sig", newline="") as f:
        rows35 = list(csv.DictReader(f))
    with p26.open("r", encoding="utf-8-sig", newline="") as f:
        rows26 = list(csv.DictReader(f))

    assert len(rows35) == 35
    assert len(rows26) == 26
    return rows35, rows26, width_report


@dataclass(frozen=True)
class ExpandedCondition:
    cond_id: str
    parent_id: str
    category: str
    perturbation_type: str
    primary_d: int
    perturbed_axes: tuple[int, ...]
    k_hat: np.ndarray           # float64 (3, 2) (ky, kx) in cycles/HR px
    d_phi_injected: np.ndarray  # float64 (3,) rad
    expected_dtheta_rad: np.ndarray  # float64 (3,) rad
    expected_dr_ratio: np.ndarray    # float64 (3,) relative radial factor delta (r'/r - 1)
    phase_order: tuple[int, int, int]
    phase_mode: str             # 'reest', 'fixed_zero', 'fixed_plus_offset'
    weight_mode: str            # 'reest', 'fixed_zero'
    is_prediction_condition: bool
    d60_deg: float


def expand_condition_actual(
    row: dict[str, str],
    k_ref: np.ndarray,
    primary_d: int,
    *,
    _neg_control_invert_angle_sign: bool = False,
) -> ExpandedCondition:
    """Actual experiment condition expansion function used for ALL gates, forward runs & features.

    All computations in float64. Equal-chord angles are computed strictly from
    `sign * 2.0 * math.asin(eta / 2.0)` (never parsed from decimal strings).
    """
    assert primary_d in (0, 1, 2), f"Invalid primary_d={primary_d}"
    k_base = np.asarray(k_ref, dtype=np.float64)
    assert k_base.shape == (3, 2)

    cid = row["cond_id"]
    pid = row["parent_id"]
    cat = row["category"]
    ptype = row["perturbation_type"]
    pmode = row["phase_mode"]
    wmode = row["weight_mode"]
    is_pred = row["is_prediction_condition"] == "1"
    val_nom = float(row["signed_value_nominal"])

    k_hat = k_base.copy()
    d_phi = np.zeros(3, dtype=np.float64)
    exp_dtheta = np.zeros(3, dtype=np.float64)
    exp_dr_ratio = np.zeros(3, dtype=np.float64)
    phase_order: tuple[int, int, int] = (0, 1, 2)
    pert_axes: list[int] = []

    if cid == "INT-00":
        pass

    elif cid in ("INT-01a", "INT-01b"):
        sgn = 1.0 if cid.endswith("a") else -1.0
        alpha = sgn * 2.0 * math.asin(0.01 / 2.0)
        k_hat[primary_d] = rotate_ky_kx(k_base[primary_d], alpha, _neg_control_invert_sign=_neg_control_invert_angle_sign)
        exp_dtheta[primary_d] = alpha
        pert_axes = [primary_d]

    elif cid.startswith("INT-02"):
        sub = cid[-1]
        d_idx = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2, "f": 2}[sub]
        sgn = 1.0 if sub in ("a", "c", "e") else -1.0
        alpha = sgn * 2.0 * math.asin(0.02 / 2.0)
        k_hat[d_idx] = rotate_ky_kx(k_base[d_idx], alpha, _neg_control_invert_sign=_neg_control_invert_angle_sign)
        exp_dtheta[d_idx] = alpha
        pert_axes = [d_idx]

    elif cid in ("INT-04a", "INT-04b"):
        sgn = 1.0 if cid.endswith("a") else -1.0
        dr = 0.01 * sgn
        k_hat[primary_d] = k_base[primary_d] * (1.0 + dr)
        exp_dr_ratio[primary_d] = dr
        pert_axes = [primary_d]

    elif cid.startswith("INT-05"):
        sub = cid[-1]
        d_idx = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2, "f": 2}[sub]
        sgn = 1.0 if sub in ("a", "c", "e") else -1.0
        dr = 0.02 * sgn
        k_hat[d_idx] = k_base[d_idx] * (1.0 + dr)
        exp_dr_ratio[d_idx] = dr
        pert_axes = [d_idx]

    elif cid in ("INT-07a", "INT-07b"):
        sgn = 1.0 if cid.endswith("a") else -1.0
        d_phi[primary_d] = 0.50 * sgn
        pert_axes = [primary_d]

    elif cid in ("INT-09a", "INT-09b"):
        sgn = 1.0 if cid.endswith("a") else -1.0
        dr = 0.02 * sgn
        k_hat = k_base * (1.0 + dr)
        exp_dr_ratio[:] = dr
        pert_axes = [0, 1, 2]

    elif cid in ("INT-10a", "INT-10b"):
        sgn = 1.0 if cid.endswith("a") else -1.0
        alpha_vec = np.full(3, sgn * 2.0 * math.asin(0.02 / 2.0), dtype=np.float64)
        k_hat = rotate_ky_kx(k_base, alpha_vec, _neg_control_invert_sign=_neg_control_invert_angle_sign)
        exp_dtheta[:] = alpha_vec
        pert_axes = [0, 1, 2]

    elif cid in ("INT-11a", "INT-11b"):
        sgn = 1.0 if cid == "INT-11a" else -1.0
        k_hat[0] = k_base[0] * (1.0 + 0.02 * sgn)
        k_hat[1] = k_base[1] * (1.0 - 0.02 * sgn)
        # Axis 2 strictly unchanged!
        exp_dr_ratio[0] = 0.02 * sgn
        exp_dr_ratio[1] = -0.02 * sgn
        pert_axes = [0, 1]

    elif cid in ("INT-12a", "INT-12b"):
        deg_mag = 2.0 if cid == "INT-12a" else 4.0
        a0 = math.radians(deg_mag)
        a1 = math.radians(-deg_mag)
        k_hat[0] = rotate_ky_kx(k_base[0], a0, _neg_control_invert_sign=_neg_control_invert_angle_sign)
        k_hat[1] = rotate_ky_kx(k_base[1], a1, _neg_control_invert_sign=_neg_control_invert_angle_sign)
        # Axis 2 strictly unchanged!
        exp_dtheta[0] = a0
        exp_dtheta[1] = a1
        pert_axes = [0, 1]

    elif cid == "INT-13":
        phase_order = (0, 2, 1)
        k_hat = k_base.copy()
        pert_axes = [0, 1, 2]

    elif cid == "INT-14":
        phase_order = (0, 2, 1)
        k_hat = -k_base.copy()
        pert_axes = [0, 1, 2]

    elif cid in ("INT-15a", "INT-16a", "INT-17a"):
        dr = 0.02
        k_hat[primary_d] = k_base[primary_d] * (1.0 + dr)
        exp_dr_ratio[primary_d] = dr
        pert_axes = [primary_d]

    elif cid in ("INT-15b", "INT-16b", "INT-17b"):
        alpha = 2.0 * math.asin(0.02 / 2.0)
        k_hat[primary_d] = rotate_ky_kx(k_base[primary_d], alpha, _neg_control_invert_sign=_neg_control_invert_angle_sign)
        exp_dtheta[primary_d] = alpha
        pert_axes = [primary_d]

    else:
        raise ValueError(f"Unhandled cond_id in expand_condition_actual: {cid} (val={val_nom})")

    d60_val = compute_d60(k_hat)
    return ExpandedCondition(
        cond_id=cid,
        parent_id=pid,
        category=cat,
        perturbation_type=ptype,
        primary_d=primary_d,
        perturbed_axes=tuple(pert_axes),
        k_hat=k_hat,
        d_phi_injected=d_phi,
        expected_dtheta_rad=exp_dtheta,
        expected_dr_ratio=exp_dr_ratio,
        phase_order=phase_order,
        phase_mode=pmode,
        weight_mode=wmode,
        is_prediction_condition=is_pred,
        d60_deg=d60_val,
    )


def verify_signed_rotation_and_expansion_gate(
    rows35: list[dict[str, str]],
    rows26: list[dict[str, str]],
    k_ref: np.ndarray,
) -> dict[str, Any]:
    """Hard pre-forward gate (Item 2 of V23_P2_DEV_REVIEWED_121.md):
    Tests the ACTUAL `expand_condition_actual` function across all primary_d in {0, 1, 2},
    all 35 conditions, and all 3 axes using complex ratio `(kx' + 1j*ky') / (kx + 1j*ky)`.
    Also runs deliberate positive and negative sign-inversion negative controls and asserts
    they are caught.
    """
    row_by_id = {r["cond_id"]: r for r in rows35}
    p26_map = {r["cond_id"]: r for r in rows26}
    z_ref = k_ref[:, 1] + 1j * k_ref[:, 0]  # kx + i ky

    max_angle_rad_err = 0.0
    max_unperturbed_l2_err = 0.0
    max_chord_abs_err = 0.0
    max_hook_2x2_k_diff = 0.0
    checked_triplets = 0

    for primary_d in (0, 1, 2):
        expanded_map: dict[str, ExpandedCondition] = {}
        for r in rows35:
            ec = expand_condition_actual(r, k_ref, primary_d)
            expanded_map[ec.cond_id] = ec
            cid = ec.cond_id

            # Check prediction CSV n_perturbed_axes alignment
            if cid in p26_map:
                exp_n_ax = int(p26_map[cid]["n_perturbed_axes"])
                if len(ec.perturbed_axes) != exp_n_ax:
                    raise AssertionError(f"{cid} primary_d={primary_d}: perturbed_axes={ec.perturbed_axes} != {exp_n_ax}")

            # Special check for INT-11/12: ONLY axes 0 and 1 move; axis 2 strictly identical
            if cid.startswith(("INT-11", "INT-12")):
                if ec.perturbed_axes != (0, 1):
                    raise AssertionError(f"{cid}: expected perturbed_axes=(0,1), got {ec.perturbed_axes}")
                if not np.array_equal(ec.k_hat[2], k_ref[2]):
                    raise AssertionError(f"{cid}: axis 2 modified! {ec.k_hat[2]} vs {k_ref[2]}")

            # Special check for INT-14: phase_order == (0, 2, 1) and k_hat == -k_ref
            if cid == "INT-14":
                if ec.phase_order != (0, 2, 1):
                    raise AssertionError(f"INT-14 phase_order mismatch: {ec.phase_order}")
                if not np.array_equal(ec.k_hat, -k_ref):
                    raise AssertionError("INT-14 k_hat is not exact -k_ref")
                continue

            if cid == "INT-13":
                if ec.phase_order != (0, 2, 1) or not np.array_equal(ec.k_hat, k_ref):
                    raise AssertionError("INT-13 phase_order or k_hat mismatch")
                continue

            # Per-axis complex ratio angle & unperturbed invariance check
            z_hat = ec.k_hat[:, 1] + 1j * ec.k_hat[:, 0]
            ratios = z_hat / z_ref
            angles_back = np.angle(ratios)  # principal value in (-pi, pi]

            for axis_d in range(3):
                checked_triplets += 1
                if axis_d not in ec.perturbed_axes:
                    diff_unp = float(np.linalg.norm(ec.k_hat[axis_d] - k_ref[axis_d]))
                    max_unperturbed_l2_err = max(max_unperturbed_l2_err, diff_unp)
                    if not np.array_equal(ec.k_hat[axis_d], k_ref[axis_d]) or ec.d_phi_injected[axis_d] != 0.0:
                        raise AssertionError(f"{cid} primary_d={primary_d} axis={axis_d}: unperturbed axis changed!")
                else:
                    ang_err = abs(float(angles_back[axis_d] - ec.expected_dtheta_rad[axis_d]))
                    max_angle_rad_err = max(max_angle_rad_err, ang_err)
                    if ang_err >= 1e-12:
                        raise AssertionError(
                            f"{cid} primary_d={primary_d} axis={axis_d}: signed angle error {ang_err:.3e} >= 1e-12 rad "
                            f"(got {angles_back[axis_d]}, expected {ec.expected_dtheta_rad[axis_d]})"
                        )
                    # Check equal-chord precision for angle perturbations in INT-01, 02, 10, 15b, 16b, 17b
                    if ec.perturbation_type == "angle" and not cid.startswith("INT-12"):
                        eta = 0.01 if cid.startswith("INT-01") else 0.02
                        chord = float(np.linalg.norm(ec.k_hat[axis_d] - k_ref[axis_d]))
                        target_chord = eta * float(np.linalg.norm(k_ref[axis_d]))
                        c_err = abs(chord - target_chord)
                        max_chord_abs_err = max(max_chord_abs_err, c_err)
                        if c_err >= 1e-15:
                            raise AssertionError(f"{cid} chord mismatch: {c_err}")

        # Verify 15/16/17 match 05/02 corresponding positive cell identically under same primary_d
        rad_ref_id = ("INT-05a", "INT-05c", "INT-05e")[primary_d]
        ang_ref_id = ("INT-02a", "INT-02c", "INT-02e")[primary_d]
        for h_rad in ("INT-15a", "INT-16a", "INT-17a"):
            diff_r = float(np.max(np.abs(expanded_map[h_rad].k_hat - expanded_map[rad_ref_id].k_hat)))
            max_hook_2x2_k_diff = max(max_hook_2x2_k_diff, diff_r)
            if not np.array_equal(expanded_map[h_rad].k_hat, expanded_map[rad_ref_id].k_hat):
                raise AssertionError(f"{h_rad} k_hat != {rad_ref_id} at primary_d={primary_d}")
        for h_ang in ("INT-15b", "INT-16b", "INT-17b"):
            diff_a = float(np.max(np.abs(expanded_map[h_ang].k_hat - expanded_map[ang_ref_id].k_hat)))
            max_hook_2x2_k_diff = max(max_hook_2x2_k_diff, diff_a)
            if not np.array_equal(expanded_map[h_ang].k_hat, expanded_map[ang_ref_id].k_hat):
                raise AssertionError(f"{h_ang} k_hat != {ang_ref_id} at primary_d={primary_d}")

    # Mandatory static negative controls: deliberately invert sign on one positive ('INT-01a')
    # and one negative ('INT-01b') rotation and assert our angle verification catches both!
    neg_controls: dict[str, Any] = {}
    for neg_cid in ("INT-01a", "INT-01b"):
        bad_ec = expand_condition_actual(row_by_id[neg_cid], k_ref, primary_d=0, _neg_control_invert_angle_sign=True)
        z_bad = bad_ec.k_hat[0, 1] + 1j * bad_ec.k_hat[0, 0]
        ang_back_bad = float(np.angle(z_bad / z_ref[0]))
        detected_err_rad = abs(ang_back_bad - float(bad_ec.expected_dtheta_rad[0]))
        caught = detected_err_rad >= 1e-12 and (ang_back_bad * float(bad_ec.expected_dtheta_rad[0]) < 0.0)
        if not caught:
            raise AssertionError(f"Negative control failed to catch inverted rotation sign on {neg_cid}!")
        neg_controls[neg_cid] = {
            "expected_rad": float(bad_ec.expected_dtheta_rad[0]),
            "deliberately_inverted_readback_rad": ang_back_bad,
            "detected_abs_err_rad": detected_err_rad,
            "caught_by_gate": True,
        }

    return {
        "status": "PASS",
        "checked_primary_d_values": [0, 1, 2],
        "checked_conditions_per_primary_d": len(rows35),
        "checked_axis_triplets": checked_triplets,
        "max_signed_angle_err_rad": max_angle_rad_err,
        "angle_tol_rad": 1e-12,
        "max_unperturbed_axis_l2_err": max_unperturbed_l2_err,
        "max_equal_chord_abs_err_cyc_hr": max_chord_abs_err,
        "max_hook_15_16_17_vs_02_05_k_diff": max_hook_2x2_k_diff,
        "int11_12_axes_0_1_only_verified": True,
        "int14_reverse_conjugate_spec_verified": True,
        "negative_controls_pos_and_neg_caught": neg_controls,
    }


# ==============================================================================
# 2. Non-Invasive Hooked Frontends (Independent of Native Comparison Path)
# ==============================================================================
@dataclass
class HookFrontendResult:
    feat_9ch: np.ndarray        # float32 (9, 256, 256)
    k_actual: np.ndarray        # float64 (3, 2)
    phi_actual: np.ndarray      # float64 (3,)
    coh_actual: np.ndarray      # float64 (3,)
    w_orient_actual: np.ndarray # float64 (3,) (ones(3) for Two-stage)
    ac_lr_complex: np.ndarray   # complex128 (3, 128, 128) after preprocessing & 3-phase DFT


def apply_raw_phase_order(raw_9_lr: np.ndarray, phase_order: tuple[int, int, int]) -> np.ndarray:
    assert raw_9_lr.shape == (9, 128, 128)
    if phase_order == (0, 1, 2):
        return raw_9_lr
    r3 = raw_9_lr.reshape(3, 3, 128, 128)
    return r3[:, list(phase_order), :, :].reshape(9, 128, 128)


def hooked_two_stage_frontend(
    raw_9_lr: np.ndarray,
    ec: ExpandedCondition,
    *,
    phi0_zero_two: np.ndarray | None = None,
    cutoff_hr: float = 0.19,
    wiener_w: float = 0.18,
    z_mod: float = 0.35,
) -> HookFrontendResult:
    """Non-invasive hooked Two-stage frontend matching `sim_demod_generic` (`run_c27_biosr4.py:110-169`).
    Origin locked at top-left (0, 0) via `np.indices((h2, w2), dtype=np.float64)`.
    `phi0_zero_two` MUST belong strictly to the Two-stage pipeline on the same config's INT-00.
    """
    raw_ord = apply_raw_phase_order(raw_9_lr, ec.phase_order)
    _, h_lr, w_lr = raw_ord.shape
    h2, w2 = h_lr * 2, w_lr * 2
    raw_3x3 = raw_ord.astype(np.float64).reshape(3, 3, h_lr, w_lr)

    eq_3x3 = np.empty_like(raw_3x3)
    means = np.empty(3, dtype=np.float64)
    for d in range(3):
        ped = float(np.percentile(raw_3x3[d], 1.0))
        sub = np.maximum(raw_3x3[d] - ped, 0.0)
        eq_3x3[d] = sub
        means[d] = float(sub.mean())
    gmean = float(means.mean())
    for d in range(3):
        eq_3x3[d] *= float(np.clip(gmean / (means[d] + 1e-8), 0.5, 2.0))

    dc_lr = eq_3x3.mean(axis=1)
    ph_vec = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac_lr = (eq_3x3 * ph_vec).mean(axis=1) * 2.0

    otf0 = build_circular_otf(h2, w2, cutoff_ratio=cutoff_hr).astype(np.float64)
    otf_sp = np.fft.ifft2(otf0)
    yy, xx = np.indices((h2, w2), dtype=np.float64)

    num = np.zeros((h2, w2), dtype=np.complex128)
    den = np.zeros((h2, w2), dtype=np.float64)
    k_act = np.zeros((3, 2), dtype=np.float64)
    phi_act = np.zeros(3, dtype=np.float64)
    coh_act = np.zeros(3, dtype=np.float64)

    for d in range(3):
        dc_hr = fourier_upsample_2x(dc_lr[d].astype(np.float32))
        c0 = np.fft.fft2(dc_hr)
        num += otf0 * c0
        den += otf0 ** 2

        k_est, phi_reest, coh_d = _blind_estimate_direction(
            dc_lr[d], ac_lr[d], ec.k_hat[d], otf0, refine_carrier=False
        )
        if ec.phase_mode == "reest":
            phi_use = float(phi_reest)
        elif ec.phase_mode == "fixed_zero":
            if phi0_zero_two is None:
                raise RuntimeError("phi0_zero_two required for fixed_zero")
            phi_use = float(phi0_zero_two[d])
        elif ec.phase_mode == "fixed_plus_offset":
            if phi0_zero_two is None:
                raise RuntimeError("phi0_zero_two required for fixed_plus_offset")
            phi_use = float(phi0_zero_two[d] + ec.d_phi_injected[d])
        else:
            raise ValueError(f"Unknown phase_mode: {ec.phase_mode}")

        k_act[d] = k_est
        phi_act[d] = phi_use
        coh_act[d] = float(coh_d)

        c_plus_sp = (
            fourier_upsample_2x(ac_lr[d].real.astype(np.float32))
            + 1j * fourier_upsample_2x(ac_lr[d].imag.astype(np.float32))
        ) * 0.5
        c_minus_sp = np.conj(c_plus_sp)
        z_mod_c = z_mod * np.exp(1j * phi_use)
        ramp_p = np.exp(-2j * np.pi * (k_est[0] * yy + k_est[1] * xx))
        ramp_m = np.conj(ramp_p)
        cp_sh = np.fft.fft2(c_plus_sp * ramp_p)
        cm_sh = np.fft.fft2(c_minus_sp * ramp_m)
        otf_p = np.abs(np.fft.fft2(otf_sp * ramp_p))
        otf_m = np.abs(np.fft.fft2(otf_sp * ramp_m))
        hp, hm = z_mod_c * otf_p, np.conj(z_mod_c) * otf_m
        num += np.conj(hp) * cp_sh + np.conj(hm) * cm_sh
        den += np.abs(hp) ** 2 + np.abs(hm) ** 2

    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    rr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    apo = np.clip(1.0 - rr / (2.0 * cutoff_hr), 0.0, 1.0)
    rec = np.fft.ifft2(apo * num / (den + wiener_w ** 2)).real
    rec = np.maximum(rec, 0.0)
    p_hi = float(np.percentile(rec, 99.95))
    if p_hi > 1e-8:
        rec = rec / p_hi
    rec_f32 = np.clip(rec, 0.0, 1.0).astype(np.float32)
    feat_9ch = np.repeat(rec_f32[None, :, :], 9, axis=0)
    return HookFrontendResult(
        feat_9ch=feat_9ch,
        k_actual=k_act,
        phi_actual=phi_act,
        coh_actual=coh_act,
        w_orient_actual=np.ones(3, dtype=np.float64),
        ac_lr_complex=ac_lr,
    )


def hooked_aniso_frontend(
    raw_9_lr: np.ndarray,
    ec: ExpandedCondition,
    *,
    phi0_zero_aniso: np.ndarray | None = None,
    w_orient_zero_aniso: np.ndarray | None = None,
    cutoff_hr: float = 0.21,
) -> HookFrontendResult:
    """Non-invasive hooked Aniso frontend matching `compute_aniso_diff_wiener_9ch` (`run_c32_suite.py:91-167`).
    `w_orient` hook applies ONLY to the AC terms of `num_joint` and `den_joint`; independent
    per-orientation channels `orient_w[d]` remain unweighted, preserving exact native behavior.
    `phi0_zero_aniso` and `w_orient_zero_aniso` MUST come strictly from Aniso's own INT-00.
    """
    raw_ord = apply_raw_phase_order(raw_9_lr, ec.phase_order)
    _, h_lr, w_lr = raw_ord.shape
    h2, w2 = h_lr * 2, w_lr * 2
    norm_9 = _gentle_equalize_minmax(raw_ord)
    r3 = norm_9.reshape(3, 3, h_lr, w_lr)
    dc_lr = r3.mean(axis=1)
    ph = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac_lr = (r3 * ph).mean(axis=1) * 2.0

    dc_hr = align_raw_stack_to_size(dc_lr.astype(np.float32), h2, w2)
    otf0 = build_circular_otf(h2, w2, cutoff_ratio=cutoff_hr).astype(np.float64)
    otf_sp = np.fft.ifft2(otf0)
    yy, xx = np.indices((h2, w2), dtype=np.float64)

    triad_est = [
        _blind_estimate_direction(dc_lr[d], ac_lr[d], ec.k_hat[d], otf0, refine_carrier=False)
        for d in range(3)
    ]
    cohs_reest = np.array([max(float(t[2]), 1e-3) for t in triad_est], dtype=np.float64)
    w_reest = (cohs_reest ** 2) / (float(np.mean(cohs_reest ** 2)) + 1e-8)
    w_reest = np.clip(w_reest, 0.15, 2.5)

    if ec.weight_mode == "reest":
        w_orient = w_reest
    elif ec.weight_mode == "fixed_zero":
        if w_orient_zero_aniso is None:
            raise RuntimeError("w_orient_zero_aniso required for fixed_zero")
        w_orient = np.asarray(w_orient_zero_aniso, dtype=np.float64).copy()
    else:
        raise ValueError(f"Unknown weight_mode: {ec.weight_mode}")

    fy = np.fft.fftfreq(h2)
    fx = np.fft.fftfreq(w2)
    rr = np.hypot(fy[:, None], fx[None, :])
    apo = np.clip(1.0 - rr / (2.05 * cutoff_hr), 0.0, 1.0)

    num_joint = np.zeros((h2, w2), dtype=np.complex128)
    den_joint = np.zeros((h2, w2), dtype=np.float64)
    orient_w = np.empty((3, h2, w2), dtype=np.float32)

    k_act = np.zeros((3, 2), dtype=np.float64)
    phi_act = np.zeros(3, dtype=np.float64)
    coh_act = np.zeros(3, dtype=np.float64)

    for d in range(3):
        k_est, phi_reest, coh_raw = triad_est[d]
        if ec.phase_mode == "reest":
            phi_use = float(phi_reest)
        elif ec.phase_mode == "fixed_zero":
            if phi0_zero_aniso is None:
                raise RuntimeError("phi0_zero_aniso required for fixed_zero")
            phi_use = float(phi0_zero_aniso[d])
        elif ec.phase_mode == "fixed_plus_offset":
            if phi0_zero_aniso is None:
                raise RuntimeError("phi0_zero_aniso required for fixed_plus_offset")
            phi_use = float(phi0_zero_aniso[d] + ec.d_phi_injected[d])
        else:
            raise ValueError(f"Unknown phase_mode: {ec.phase_mode}")

        k_act[d] = k_est
        phi_act[d] = phi_use
        coh_act[d] = float(coh_raw)

        dc_f = fourier_upsample_2x(dc_lr[d].astype(np.float32))
        num_d = otf0 * np.fft.fft2(dc_f)
        den_d = otf0 ** 2

        c_plus_sp = (
            fourier_upsample_2x(ac_lr[d].real.astype(np.float32))
            + 1j * fourier_upsample_2x(ac_lr[d].imag.astype(np.float32))
        ) * 0.5
        c_plus_filt = np.fft.ifft2(np.fft.fft2(c_plus_sp) * (otf0 > 1e-3))
        c_minus_filt = np.conj(c_plus_filt)

        ramp_p = np.exp(-2j * np.pi * (k_est[0] * yy + k_est[1] * xx))
        ramp_m = np.conj(ramp_p)
        z_mod = 0.35 * np.exp(1j * phi_use)
        otf_p = np.abs(np.fft.fft2(otf_sp * ramp_p))
        otf_m = np.abs(np.fft.fft2(otf_sp * ramp_m))
        hp, hm = z_mod * otf_p, np.conj(z_mod) * otf_m

        ac_num = np.conj(hp) * np.fft.fft2(c_plus_filt * ramp_p) + np.conj(hm) * np.fft.fft2(c_minus_filt * ramp_m)
        ac_den = np.abs(hp) ** 2 + np.abs(hm) ** 2

        # Independent per-orientation Wiener channel (w=0.18) — NOT scaled by w_orient!
        rec_d = np.maximum(np.fft.ifft2(apo * (num_d + ac_num) / (den_d + ac_den + 0.18 ** 2)).real, 0.0)
        lo_d, hi_d = float(rec_d.min()), float(rec_d.max())
        orient_w[d] = ((rec_d - lo_d) / (hi_d - lo_d + 1e-8)).astype(np.float32)

        # Joint accumulation: w_orient ONLY on AC terms of num_joint and den_joint!
        num_joint += num_d + w_orient[d] * ac_num
        den_joint += den_d + w_orient[d] * ac_den

    ws = []
    for w_val in (0.50, 0.16, 0.04):
        rec = np.maximum(np.fft.ifft2(apo * num_joint / (den_joint + w_val ** 2)).real, 0.0)
        lo, hi = float(rec.min()), float(rec.max())
        ws.append(((rec - lo) / (hi - lo + 1e-8)).astype(np.float32))

    dow = np.stack([ws[0], ws[1] - ws[0], ws[2] - ws[1]], axis=0).astype(np.float32)
    feat_9ch = np.concatenate([dc_hr, dow, orient_w], axis=0).astype(np.float32)
    return HookFrontendResult(
        feat_9ch=feat_9ch,
        k_actual=k_act,
        phi_actual=phi_act,
        coh_actual=coh_act,
        w_orient_actual=w_orient,
        ac_lr_complex=ac_lr,
    )


# ==============================================================================
# 3. Broadband Biomimetic Synthetic Object & SIM Stack Generator (22201 ONLY)
# ==============================================================================
@dataclass
class SyntheticConfigSample:
    config_idx: int
    config_id: str
    class_idx: int
    class_name: str
    local_idx: int
    primary_d: int
    phases_0: np.ndarray     # float64 (3,)
    gt_hr: np.ndarray        # float32 (256, 256) in [0, 1]
    raw_9_lr: np.ndarray     # float32 (9, 128, 128)


def _postprocess_broadband_object(canvas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = canvas.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    cy = h / 2.0 + rng.uniform(-14.0, 14.0)
    cx = w / 2.0 + rng.uniform(-14.0, 14.0)
    cell_env = np.exp(-0.5 * (((yy - cy) ** 2 + (xx - cx) ** 2) / (92.0 ** 2)))
    smooth_bg = 0.06 * cell_env * (0.6 + 0.4 * ndi.gaussian_filter(rng.uniform(0.0, 1.0, size=(h, w)), sigma=24.0))
    obj = 0.02 + np.maximum(canvas, 0.0) * (0.35 + 0.65 * cell_env) + smooth_bg
    p_hi = float(np.percentile(obj, 99.9))
    if p_hi > 1e-8:
        obj = obj * (0.96 / p_hi)
    return np.clip(obj, 0.0, 1.0).astype(np.float32)


def _gen_class0_anisotropic_filaments(rng: np.random.Generator, k_ref: np.ndarray, primary_d: int, h: int = 256, w: int = 256) -> np.ndarray:
    yy, xx = np.indices((h, w), dtype=np.float64)
    cy, cx = h / 2.0, w / 2.0
    base_ang = float(np.arctan2(k_ref[primary_d, 0], k_ref[primary_d, 1])) + math.radians(rng.uniform(-18.0, 18.0))
    canvas = np.zeros((h, w), dtype=np.float64)

    # 7 primary sub-diffraction filament doublets with widefield backbone + SR protofilament modulation
    for _ in range(7):
        ang = base_ang + math.radians(rng.uniform(-16.0, 16.0))
        ny, nx = math.sin(ang), math.cos(ang)
        ty, tx = -nx, ny
        offset = rng.uniform(-82.0, 82.0)
        t_center = rng.uniform(-25.0, 25.0)
        seg_len = rng.uniform(55.0, 95.0)
        u_perp = (yy - cy) * ny + (xx - cx) * nx - offset
        u_tang = (yy - cx) * ty + (xx - cx) * tx - t_center
        # Fix ty/tx center coordinate properly around (cy, cx)
        u_tang = (yy - cy) * ty + (xx - cx) * tx - t_center
        # Gentle bending along tangent
        bend = rng.uniform(-0.0015, 0.0015) * (u_tang ** 2)
        u_p = u_perp - bend

        sep = rng.uniform(3.0, 4.4)
        sig = rng.uniform(0.82, 1.15)
        amp = rng.uniform(0.55, 0.95)
        env_t = np.exp(-((u_tang / seg_len) ** 6))

        doublet = np.exp(-0.5 * ((u_p - 0.5 * sep) / sig) ** 2) + np.exp(-0.5 * ((u_p + 0.5 * sep) / sig) ** 2)
        f_bead = rng.uniform(0.16, 0.26)
        ph_bead = rng.uniform(0.0, 2.0 * math.pi)
        bead_mod = 1.0 + 0.34 * np.cos(2.0 * math.pi * f_bead * u_tang + ph_bead)

        f_proto = rng.uniform(0.23, 0.31)
        ph_proto = rng.uniform(0.0, 2.0 * math.pi)
        proto_env = np.exp(-0.5 * (u_p / (sep + 1.6)) ** 2) * env_t
        proto = 0.32 * proto_env * (1.0 + np.cos(2.0 * math.pi * f_proto * u_p + ph_proto))

        canvas += amp * (doublet * bead_mod * env_t + proto)

    # 4 crossing secondary filaments at oblique angles for realistic 2D overlap support
    for _ in range(4):
        ang = base_ang + math.radians(rng.uniform(42.0, 138.0))
        ny, nx = math.sin(ang), math.cos(ang)
        ty, tx = -nx, ny
        offset = rng.uniform(-75.0, 75.0)
        u_p = (yy - cy) * ny + (xx - cx) * nx - offset
        u_t = (yy - cy) * ty + (xx - cx) * tx
        sig = rng.uniform(0.90, 1.25)
        f_ax = rng.uniform(0.17, 0.27)
        ph_ax = rng.uniform(0.0, 2.0 * math.pi)
        env_t = np.exp(-((u_t / rng.uniform(60.0, 95.0)) ** 6))
        canvas += rng.uniform(0.38, 0.68) * np.exp(-0.5 * (u_p / sig) ** 2) * (1.0 + 0.35 * np.cos(2.0 * math.pi * f_ax * u_t + ph_ax)) * env_t

    return _postprocess_broadband_object(canvas, rng)


def _gen_class1_curved_bundles(rng: np.random.Generator, h: int = 256, w: int = 256) -> np.ndarray:
    yy, xx = np.indices((h, w), dtype=np.float64)
    cy, cx = h / 2.0, w / 2.0
    canvas = np.zeros((h, w), dtype=np.float64)

    for b_idx in range(6):
        ang = (b_idx * math.pi / 6.0) + rng.uniform(-0.28, 0.28)
        ny, nx = math.sin(ang), math.cos(ang)
        ty, tx = -nx, ny
        y0 = cy + rng.uniform(-55.0, 55.0)
        x0 = cx + rng.uniform(-55.0, 55.0)
        u_perp = (yy - y0) * ny + (xx - x0) * nx
        u_tang = (yy - y0) * ty + (xx - x0) * tx

        curv = rng.choice([-1.0, 1.0]) * rng.uniform(0.0022, 0.0048)
        und_amp = rng.uniform(4.0, 9.0)
        und_period = rng.uniform(42.0, 75.0)
        und_ph = rng.uniform(0.0, 2.0 * math.pi)
        centerline = curv * (u_tang ** 2) + und_amp * np.sin(2.0 * math.pi * u_tang / und_period + und_ph)
        d_n = u_perp - centerline

        sep = rng.uniform(3.1, 4.5)
        sig = rng.uniform(0.85, 1.18)
        seg_len = rng.uniform(62.0, 98.0)
        env_t = np.exp(-((u_tang / seg_len) ** 6))

        # 3-strand sub-diffraction bundle + transverse/axial striation
        triplet = (
            np.exp(-0.5 * ((d_n - sep) / sig) ** 2)
            + 0.85 * np.exp(-0.5 * (d_n / sig) ** 2)
            + np.exp(-0.5 * ((d_n + sep) / sig) ** 2)
        )
        f_st = rng.uniform(0.22, 0.30)
        ph_st = rng.uniform(0.0, 2.0 * math.pi)
        striation = 1.0 + 0.30 * np.cos(2.0 * math.pi * f_st * u_tang + ph_st)

        f_tr = rng.uniform(0.21, 0.28)
        ph_tr = rng.uniform(0.0, 2.0 * math.pi)
        tr_wave = 0.25 * np.exp(-0.5 * (d_n / (sep + 2.0)) ** 2) * (1.0 + np.cos(2.0 * math.pi * f_tr * d_n + ph_tr))

        canvas += rng.uniform(0.50, 0.88) * env_t * (triplet * striation + tr_wave)

    return _postprocess_broadband_object(canvas, rng)


def _gen_class2_isotropic_puncta_rings(rng: np.random.Generator, h: int = 256, w: int = 256) -> np.ndarray:
    yy, xx = np.indices((h, w), dtype=np.float64)
    canvas = np.zeros((h, w), dtype=np.float64)

    # 22 CCP-like sub-diffraction hollow vesicle rings with internal high-frequency pore lattice
    for _ in range(22):
        ry = rng.uniform(28.0, h - 28.0)
        rx = rng.uniform(28.0, w - 28.0)
        rad = rng.uniform(2.2, 5.2)
        rim_sig = rng.uniform(0.78, 1.05)
        dist = np.hypot(yy - ry, xx - rx)
        ring = np.exp(-0.5 * ((dist - rad) / rim_sig) ** 2)

        ang_lat = rng.uniform(0.0, math.pi)
        f_lat = rng.uniform(0.23, 0.30)
        ph_lat = rng.uniform(0.0, 2.0 * math.pi)
        u_lat = (yy - ry) * math.sin(ang_lat) + (xx - rx) * math.cos(ang_lat)
        pore = 0.32 * np.exp(-0.5 * (dist / (rad + 1.2)) ** 2) * (1.0 + np.cos(2.0 * math.pi * f_lat * u_lat + ph_lat))
        canvas += rng.uniform(0.60, 1.00) * (ring + pore)

    # 18 sub-diffraction close puncta pairs across isotropic random orientations
    for _ in range(18):
        py = rng.uniform(26.0, h - 26.0)
        px = rng.uniform(26.0, w - 26.0)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        sep = rng.uniform(2.8, 4.2)
        psig = rng.uniform(0.75, 0.98)
        dy = 0.5 * sep * math.sin(ang)
        dx = 0.5 * sep * math.cos(ang)
        pair = (
            np.exp(-0.5 * (((yy - (py - dy)) ** 2 + (xx - (px - dx)) ** 2) / (psig ** 2)))
            + np.exp(-0.5 * (((yy - (py + dy)) ** 2 + (xx - (px + dx)) ** 2) / (psig ** 2)))
        )
        canvas += rng.uniform(0.55, 0.95) * pair

    return _postprocess_broadband_object(canvas, rng)


def forward_sim_9ch(
    obj_hr: np.ndarray,
    k_ref: np.ndarray,
    otf_hr: np.ndarray,
    phases_0: np.ndarray,
    *,
    modulation: float = 0.80,
    photons: float = 900.0,
    read_std: float = 0.004,
    pedestal: float = 0.04,
    rng: np.random.Generator,
) -> np.ndarray:
    """Physical 2D-SIM 9-frame forward model matching `audit_c24_4_causal_pairs.forward_sim_stack`."""
    obj = np.maximum(obj_hr, 0.0).astype(np.float64)
    h2, w2 = obj.shape
    yy, xx = np.indices((h2, w2), dtype=np.float64)

    clean_frames = np.empty((3, 3, h2 // 2, w2 // 2), dtype=np.float64)
    for d in range(3):
        ky, kx = float(k_ref[d, 0]), float(k_ref[d, 1])
        base_arg = 2.0 * math.pi * (ky * yy + kx * xx) + float(phases_0[d])
        for p in range(3):
            illum = 1.0 + modulation * np.cos(base_arg + 2.0 * math.pi * p / 3.0)
            excited = obj * illum
            blurred = np.fft.ifft2(np.fft.fft2(excited) * otf_hr).real
            blurred = np.maximum(blurred, 0.0)
            sensor = blurred.reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3)) + pedestal
            clean_frames[d, p] = sensor

    sig_only = np.maximum(clean_frames - pedestal, 0.0)
    shot = rng.poisson(sig_only * photons).astype(np.float64) / photons + pedestal
    noisy = shot + rng.normal(0.0, read_std, size=clean_frames.shape)
    noisy = np.maximum(noisy, 0.0)
    return noisy.reshape(9, h2 // 2, w2 // 2).astype(np.float32)


def generate_dev_stream_22201(cfg: dict[str, Any] | None = None) -> list[SyntheticConfigSample]:
    """Generate the 18 broadband configurations for Dev Stream 22201 ONLY (in-memory)."""
    if cfg is None:
        cfg = load_frozen_generator_config()
    stream_id = int(cfg["stream_id"])
    if stream_id != ALLOWED_DEV_STREAM:
        raise RuntimeError(f"SECURITY HALT: Only stream {ALLOWED_DEV_STREAM} is authorized in Phase II (got {stream_id})!")

    k_ref = get_k_ref_cyc_hr(cfg)
    h2, w2 = cfg["grid_and_optics"]["hr_shape"]
    cutoff_fwd = float(cfg["grid_and_optics"]["forward_otf_cutoff_cyc_per_hr"])
    mod_depth = float(cfg["grid_and_optics"]["illumination_modulation_depth"])
    photons = float(cfg["grid_and_optics"]["photon_budget"])
    read_std = float(cfg["grid_and_optics"]["read_noise_std"])
    pedestal = float(cfg["grid_and_optics"]["pedestal"])
    class_names = list(cfg["rng_derivation"]["classes_in_order"])

    otf_hr = build_circular_otf(h2, w2, cutoff_ratio=cutoff_fwd).astype(np.float64)
    root_ss = np.random.SeedSequence(ALLOWED_DEV_STREAM)
    config_seqs = root_ss.spawn(18)

    samples: list[SyntheticConfigSample] = []
    for j in range(18):
        class_idx = j // 6
        local_idx = j % 6
        primary_d = local_idx % 3
        cname = class_names[class_idx]

        obj_ss, acq_ss = config_seqs[j].spawn(2)
        rng_obj = np.random.default_rng(obj_ss)
        rng_acq = np.random.default_rng(acq_ss)

        if class_idx == 0:
            gt_hr = _gen_class0_anisotropic_filaments(rng_obj, k_ref, primary_d, h=h2, w=w2)
        elif class_idx == 1:
            gt_hr = _gen_class1_curved_bundles(rng_obj, h=h2, w=w2)
        else:
            gt_hr = _gen_class2_isotropic_puncta_rings(rng_obj, h=h2, w=w2)

        phases_0 = rng_acq.uniform(0.0, 2.0 * math.pi, size=3).astype(np.float64)
        raw_9_lr = forward_sim_9ch(
            gt_hr,
            k_ref,
            otf_hr,
            phases_0,
            modulation=mod_depth,
            photons=photons,
            read_std=read_std,
            pedestal=pedestal,
            rng=rng_acq,
        )
        assert np.all(np.isfinite(gt_hr)) and np.all(np.isfinite(raw_9_lr))
        samples.append(
            SyntheticConfigSample(
                config_idx=j,
                config_id=f"dev22201_cfg{j:02d}",
                class_idx=class_idx,
                class_name=cname,
                local_idx=local_idx,
                primary_d=primary_d,
                phases_0=phases_0,
                gt_hr=gt_hr,
                raw_9_lr=raw_9_lr,
            )
        )
    return samples


# ==============================================================================
# 4. Evaluation Metrics (HF15 / HF22) & Locked L1/L2/L3/B2/B3 Feature Extractors
# ==============================================================================
def compute_hf_band_corr(pred: np.ndarray, gt: np.ndarray, f_lo: float, f_hi: float) -> float:
    """Demean -> separable Hann window -> 2D FFT -> real part of complex cosine similarity in [f_lo, f_hi]."""
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    assert p.shape == g.shape and p.ndim == 2
    h, w = p.shape
    wy = np.hanning(h)
    wx = np.hanning(w)
    win = np.outer(wy, wx)
    fp = np.fft.fft2((p - float(p.mean())) * win)
    fg = np.fft.fft2((g - float(g.mean())) * win)
    fy = np.fft.fftfreq(h)
    fx = np.fft.fftfreq(w)
    rr = np.hypot(fy[:, None], fx[None, :])
    mask = (rr >= f_lo) & (rr <= f_hi)
    vp = fp[mask]
    vg = fg[mask]
    den = float(np.linalg.norm(vp) * np.linalg.norm(vg))
    if den <= 1e-12:
        raise RuntimeError(f"Zero-energy band [{f_lo}, {f_hi}] encountered in compute_hf_band_corr (den={den})!")
    return float(np.vdot(vp, vg).real / den)


def precompute_raw_sample_observables(raw_9_lr: np.ndarray, k_ref: np.ndarray) -> dict[str, Any]:
    """Precompute raw-measurement observables strictly from `raw_9_lr` and `k_ref` (ZERO GT, ZERO model output).
    Locked BEFORE observing any model scores (Item 5 of V23_P2_DEV_REVIEWED_121.md).
    """
    assert raw_9_lr.shape == (9, 128, 128)
    _, h_lr, w_lr = raw_9_lr.shape
    h2, w2 = h_lr * 2, w_lr * 2

    # 1. Raw preprocessing for Aniso overlap coherence c_raw(k)
    norm_9 = _gentle_equalize_minmax(raw_9_lr)
    r3 = norm_9.reshape(3, 3, h_lr, w_lr)
    dc_lr_eq = r3.mean(axis=1)
    ph = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac_lr_eq = (r3 * ph).mean(axis=1) * 2.0
    otf0 = build_circular_otf(h2, w2, cutoff_ratio=0.21).astype(np.float64)

    cohs_ref = np.array(
        [
            max(float(_blind_estimate_direction(dc_lr_eq[d], ac_lr_eq[d], k_ref[d], otf0, refine_carrier=False)[2]), 1e-3)
            for d in range(3)
        ],
        dtype=np.float64,
    )
    w_ref = np.clip((cohs_ref ** 2) / (float(np.mean(cohs_ref ** 2)) + 1e-8), 0.15, 2.5)

    # 2. Raw widefield DC wedge energy fractions E_wedge_rawDC(d) in 0.04-0.18 cyc/HR px, +/-15 deg
    raw_01 = norm_raw_01(raw_9_lr).astype(np.float64)
    dc_mean_lr = raw_01.mean(axis=0)  # (128, 128) widefield average across all 9 frames
    win_lr = np.outer(np.hanning(h_lr), np.hanning(w_lr))
    spec_dc = np.fft.fft2((dc_mean_lr - float(dc_mean_lr.mean())) * win_lr)
    power_dc = np.abs(spec_dc) ** 2

    # LR grid frequencies converted to cycles / HR pixel (* 0.5)
    fy_hr = np.fft.fftfreq(h_lr) * 0.5
    fx_hr = np.fft.fftfreq(w_lr) * 0.5
    rr_hr = np.hypot(fy_hr[:, None], fx_hr[None, :])
    band_mask = (rr_hr >= 0.04) & (rr_hr <= 0.18)
    total_band_energy = float(np.sum(power_dc[band_mask]))
    if not np.isfinite(total_band_energy) or total_band_energy <= 1e-20:
        raise RuntimeError(f"HALT: Zero/non-finite raw DC band energy in [0.04, 0.18] cyc/HR px: {total_band_energy}")

    ang_grid = np.arctan2(fy_hr[:, None], fx_hr[None, :])
    half_wedge_rad = math.radians(15.0)
    e_wedge = np.zeros(3, dtype=np.float64)
    for d in range(3):
        theta_d = float(np.arctan2(k_ref[d, 0], k_ref[d, 1]))
        # Undirected orientation difference modulo pi in [-pi/2, pi/2)
        d_ang = np.abs(((ang_grid - theta_d + 0.5 * math.pi) % math.pi) - 0.5 * math.pi)
        wedge_mask = band_mask & (d_ang <= half_wedge_rad)
        e_wedge[d] = float(np.sum(power_dc[wedge_mask]) / total_band_energy)

    return {
        "dc_lr_eq": dc_lr_eq,
        "ac_lr_eq": ac_lr_eq,
        "otf0": otf0,
        "cohs_ref": cohs_ref,
        "w_ref": w_ref,
        "e_wedge_raw_dc": e_wedge,
        "total_band_energy": total_band_energy,
    }


def extract_predictor_features_for_row(
    ec: ExpandedCondition,
    p26_row: dict[str, str],
    k_ref: np.ndarray,
    raw_obs: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Extract locked feature vectors for L1 (2D), L2 (5D), L3 (7D), B2 (3D), and B3=ALT1 (7D).
    Uses ONLY known k_ref, k_hat, d_phi_injected, condition metadata, and raw_9_lr observables.
    """
    k_base = np.asarray(k_ref, dtype=np.float64)
    k_hat = np.asarray(ec.k_hat, dtype=np.float64)
    d_phi = np.asarray(ec.d_phi_injected, dtype=np.float64)

    r_base = np.linalg.norm(k_base, axis=1)
    r_hat = np.linalg.norm(k_hat, axis=1)
    dr = r_hat - r_base
    dk = np.linalg.norm(k_hat - k_base, axis=1)
    dk_perp = np.sqrt(np.maximum(dk ** 2 - dr ** 2, 0.0))

    # Signed angle theta = atan2(ky, kx) -> complex ratio (kx' + i ky') / (kx + i ky)
    z_base = k_base[:, 1] + 1j * k_base[:, 0]
    z_hat = k_hat[:, 1] + 1j * k_hat[:, 0]
    signed_dtheta = np.angle(z_hat / z_base)  # == arctan2(kx*ky' - ky*kx', kx*kx' + ky*ky')

    d_phi_wrap = (d_phi + math.pi) % (2.0 * math.pi) - math.pi
    one_minus_cos_phi = 1.0 - np.cos(d_phi_wrap)

    # L1 (2 features)
    f_l1 = np.array([float(np.mean(dk)), float(np.mean(one_minus_cos_phi))], dtype=np.float64)

    # L2 (5 features)
    x1 = float(np.mean(dr))
    x2 = float(np.mean(np.abs(dr)))
    x3 = float(np.mean(dk_perp))
    x4 = float(np.std(dk, ddof=0))
    x5 = float(np.mean(one_minus_cos_phi))
    f_l2 = np.array([x1, x2, x3, x4, x5], dtype=np.float64)

    # B3 = ALT1 (7 features: L2 + mean(signed_dtheta) + mean(sin(wrap(d_phi))))
    x6_b3 = float(np.mean(signed_dtheta))
    x7_b3 = float(np.mean(np.sin(d_phi_wrap)))
    f_b3 = np.array([x1, x2, x3, x4, x5, x6_b3, x7_b3], dtype=np.float64)

    # B2 (3 features: float(n_perturbed_axes), type_code {radius:0, angle:1, phase:2}, total norm)
    type_code_map = {"radius": 0.0, "angle": 1.0, "phase": 2.0}
    n_ax = float(p26_row["n_perturbed_axes"])
    t_code = type_code_map[p26_row["perturbation_type"]]
    mag_norm = float(math.sqrt(float(np.sum(dk ** 2)) + float(np.sum(one_minus_cos_phi ** 2))))
    f_b2 = np.array([n_ax, t_code, mag_norm], dtype=np.float64)

    # L3 (7 features: L2 + raw active-weight shift + raw DC wedge spectral alignment)
    dc_lr_eq = raw_obs["dc_lr_eq"]
    ac_lr_eq = raw_obs["ac_lr_eq"]
    otf0 = raw_obs["otf0"]
    cohs_hat = np.array(
        [
            max(float(_blind_estimate_direction(dc_lr_eq[d], ac_lr_eq[d], k_hat[d], otf0, refine_carrier=False)[2]), 1e-3)
            for d in range(3)
        ],
        dtype=np.float64,
    )
    w_hat = np.clip((cohs_hat ** 2) / (float(np.mean(cohs_hat ** 2)) + 1e-8), 0.15, 2.5)
    x6_l3 = float(np.sum(np.abs(w_hat - raw_obs["w_ref"])))
    x7_l3 = float(np.sum(raw_obs["e_wedge_raw_dc"] * dk))
    f_l3 = np.array([x1, x2, x3, x4, x5, x6_l3, x7_l3], dtype=np.float64)

    out = {"L1": f_l1, "L2": f_l2, "L3": f_l3, "B2": f_b2, "B3": f_b3}
    for k_name, vec in out.items():
        if not np.all(np.isfinite(vec)):
            raise RuntimeError(f"Non-finite feature in {k_name} for {ec.cond_id}: {vec}")
    return out
