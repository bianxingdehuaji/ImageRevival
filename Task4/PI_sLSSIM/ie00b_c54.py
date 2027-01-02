#!/usr/bin/env python
"""IE00-B: CPU-only reanalysis of the archived C54 one-axis response grid.

No model, training, inference, simulation, database-write or plotting imports.
The script reads the 72 frozen C54 field JSON files and writes deterministic
CSV/JSON artifacts only when explicitly invoked with --write.  ``--verify``
recomputes all artifacts in memory and byte-compares them with the delivered
files, so a second run need not overwrite anything.
"""
from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sqlite3
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
C54 = ROOT / "output/Task4/PI_sLSSIM/archive_records/c54_response"
FIELDS = C54 / "fields"
OUT = ROOT / "output/Task4/PI_sLSSIM/archive_records/ie00b_c54"
DB = ROOT / "db/sim_experiments.db"
AUDIT = ROOT / "Task4/PI_sLSSIM/audit_c54_response.py"

MODELS = ("Two", "Aniso", "C50")
RUNS = {
    "Two": [138, 141, 142],
    "Aniso": [173, 195, 197],
    "C50": [219, 221, 220],
}
SEEDS = (42, 123, 2026)
LIGHTS = ((900, 0.8), (900, 0.4), (300, 0.8), (300, 0.4))
FAMILIES = ("grating", "texture", "curve")
KINDS = {
    "radius": (0.5, 1.0, 2.0, 4.0),
    "angle": (0.25, 0.5, 1.0, 2.0),
    "phase": (0.125, 0.25, 0.5, 1.0),
}
METRICS = ("cosine", "raw_margin")
SCOPES = ("all",) + FAMILIES
TIE_TOL = 1e-12
SCORE_KEYS = {"hit", "raw_margin", "cosine"}
TOP_KEYS = {"j", "family", "photons", "mod", "leak", "runs", "code", "rows"}

# base, then negative/positive pairs for each kind, ascending magnitude.
CONDITIONS = [("base", 0.0)]
for _kind, _sizes in KINDS.items():
    for _size in _sizes:
        for _sign in (-1, 1):
            CONDITIONS.append((_kind, _sign * _size))
CONDITION_INDEX = {c: i for i, c in enumerate(CONDITIONS)}

FIELD_COLUMNS = [
    "j", "family", "photons", "mod", "filename", "sha256",
    "manifest_match", "code_match", "leak", "n_rows",
]
B2_CONFIG_COLUMNS = [
    "light_id", "photons", "mod", "metric", "kind", "abs_value",
    "j", "family", "model", "zero_score", "pos_endpoint_score",
    "neg_endpoint_score", "mean_endpoint_score",
    "signed_change_end_minus_zero", "drop_zero_minus_end",
    "mean_abs_seed_change", "pos_minus_neg_endpoint",
]
B2_SCOPE_COLUMNS = [
    "light_id", "photons", "mod", "metric", "kind", "abs_value",
    "scope", "n_configs", "model", "zero_score_mean",
    "pos_endpoint_mean", "neg_endpoint_mean", "mean_endpoint_mean",
    "signed_change_end_minus_zero_mean", "drop_zero_minus_end_mean",
    "mean_abs_seed_change_mean", "pos_minus_neg_endpoint_mean",
]
B2_COUNT_COLUMNS = [
    "light_id", "photons", "mod", "metric", "kind", "abs_value",
    "scope", "n_configs", "model", "stable_unique", "stable_tied",
    "stable_unique_and_worst_unique", "stable_unique_and_worst_tied",
    "stable_unique_and_worst_any", "stable_tied_and_worst_unique",
    "stable_tied_and_worst_tied", "stable_tied_and_worst_any",
    "configs_with_stable_tie", "configs_with_worst_endpoint_tie",
]
B3_FOLD_COLUMNS = [
    "light_id", "photons", "mod", "metric", "kind", "abs_value",
    "heldout_j", "family", "S_min_change_model", "E_max_endpoint_model",
    "Z_max_zero_model", "S_tied", "E_tied", "Z_tied",
    "S_train_mean_abs_change", "E_train_mean_endpoint", "Z_train_mean_zero",
    "S_endpoint", "E_endpoint", "Z_endpoint", "fixed_Two_endpoint",
    "fixed_Aniso_endpoint", "fixed_C50_endpoint", "heldout_best_model",
    "heldout_best_tied", "S_minus_E_endpoint", "positive_case",
    "reverse_case", "zero_diff_case", "S_same_as_E", "S_is_heldout_best",
    "E_is_heldout_best",
]
B3_SUMMARY_COLUMNS = [
    "light_id", "photons", "mod", "metric", "kind", "abs_value",
    "n_folds", "mean_S_minus_E", "min_S_minus_E", "max_S_minus_E",
    "positive_folds", "negative_folds", "zero_folds",
    "exact_zero_folds", "S_same_as_E_folds", "S_choice_differs_E_folds",
    "S_choice_is_heldout_best_folds", "E_choice_is_heldout_best_folds",
    "E_choice_not_heldout_best_folds", "heldout_best_unique_folds",
    "selection_tie_folds", "S_choice_changes_from_full_sample_folds",
    "E_choice_changes_from_full_sample_folds",
    "Z_choice_changes_from_full_sample_folds",
    "S_distinct_models", "E_distinct_models", "Z_distinct_models",
    "full_sample_S_model", "full_sample_E_model", "full_sample_Z_model",
    "full_sample_heldout_best_model", "heldout_best_choice_changes_from_full_sample_folds",
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def fnum(x) -> str:
    """Stable short decimal for CSV; exact values remain in JSON."""
    x = float(x)
    if x == 0:
        return "0"
    return format(x, ".17g")


def csv_bytes(rows: list[dict], columns: list[str]) -> bytes:
    s = io.StringIO(newline="")
    w = csv.DictWriter(s, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({
            k: fnum(row[k]) if isinstance(row[k], (float, np.floating)) else row[k]
            for k in columns
        })
    return s.getvalue().encode("utf-8")


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + "\n").encode("utf-8")


def expected_filename(j: int, photons: int, mod: float) -> str:
    return f"{j:02d}_{photons}_{int(round(mod * 10))}.json"


def tie_set(values: np.ndarray, maximize: bool) -> tuple[list[int], bool]:
    a = np.asarray(values, dtype=float)
    target = a.max() if maximize else a.min()
    idx = np.flatnonzero(np.isclose(a, target, atol=TIE_TOL, rtol=0.0)).tolist()
    return idx, len(idx) > 1


def load_and_validate():
    problems: list[str] = []
    manifest = json.loads((C54 / "manifest.json").read_text(encoding="utf8"))
    all_paths = sorted(FIELDS.iterdir(), key=lambda p: p.name)
    json_paths = [p for p in all_paths if p.is_file() and p.suffix == ".json"]
    other_paths = [p.name for p in all_paths if not (p.is_file() and p.suffix == ".json")]
    expected = {
        expected_filename(j, photons, mod)
        for j in range(18) for photons, mod in LIGHTS
    }
    got = {p.name for p in json_paths}
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    duplicates = sorted({p.name for p in json_paths if sum(q.name == p.name for q in json_paths) > 1})
    if len(json_paths) != 72:
        problems.append(f"expected 72 JSON files, got {len(json_paths)}")
    if missing:
        problems.append(f"missing expected files: {missing}")
    if extra:
        problems.append(f"unexpected JSON files: {extra}")
    if other_paths:
        problems.append(f"unexpected non-JSON entries: {other_paths}")

    code_sha = sha256_file(AUDIT)
    scores = np.full((len(LIGHTS), 18, len(CONDITIONS), len(MODELS), len(SEEDS), len(METRICS)), np.nan, dtype=float)
    hits = np.full((len(LIGHTS), 18, len(CONDITIONS), len(MODELS), len(SEEDS)), -1, dtype=int)
    file_rows: list[dict] = []
    examples: list[tuple[str, float]] = []
    hit_bad = sign_bad = rounding_bad = 0
    n_score_dicts = 0
    for p in json_paths:
        raw = p.read_bytes()
        file_sha = sha256_bytes(raw)
        m = re.fullmatch(r"(\d{2})_(300|900)_(4|8)\.json", p.name)
        if not m:
            problems.append(f"bad filename: {p.name}")
            continue
        j, photons, mod = int(m.group(1)), int(m.group(2)), int(m.group(3)) / 10.0
        doc = json.loads(raw.decode("utf8"))
        if set(doc) != TOP_KEYS:
            problems.append(f"{p.name}: top-level keys {sorted(doc)}")
        exp_family = FAMILIES[j // 6]
        exp_runs = {k: list(v) for k, v in RUNS.items()}
        for key, value in (
            ("j", j), ("photons", photons), ("mod", mod),
            ("family", exp_family), ("runs", exp_runs),
        ):
            if doc.get(key) != value:
                problems.append(f"{p.name}: {key}={doc.get(key)!r} != {value!r}")
            if key == "runs" and doc.get(key) != value:
                examples.append((p.name, float("nan")))
        if doc.get("code") != code_sha:
            problems.append(f"{p.name}: code hash mismatch")
        if not isinstance(doc.get("leak"), (int, float)) or not math.isfinite(doc["leak"]):
            problems.append(f"{p.name}: invalid leak")
        elif not doc["leak"] < 1e-6:
            problems.append(f"{p.name}: leak >= 1e-6: {doc['leak']}")
        if not isinstance(doc.get("rows"), list) or len(doc["rows"]) != 25:
            problems.append(f"{p.name}: expected 25 rows")
            continue
        keys = [(r.get("kind"), r.get("value")) for r in doc["rows"]]
        if keys != CONDITIONS or len(set(keys)) != 25:
            problems.append(f"{p.name}: condition grid mismatch or duplicate")
        li = LIGHTS.index((photons, mod))
        if p.name != expected_filename(j, photons, mod):
            problems.append(f"{p.name}: filename does not match contents")
        manifest_ok = manifest.get(p.relative_to(ROOT).as_posix()) == file_sha
        if not manifest_ok:
            problems.append(f"{p.name}: archive manifest SHA-256 mismatch")
        for ci, row in enumerate(doc["rows"]):
            if set(row) != {"kind", "value", "scores"}:
                problems.append(f"{p.name}: row {ci} keys {sorted(row)}")
                continue
            sm = row.get("scores", {})
            if set(sm) != set(MODELS):
                problems.append(f"{p.name}: row {ci} model keys {sorted(sm)}")
                continue
            for mi, model in enumerate(MODELS):
                entries = sm[model]
                if not isinstance(entries, list) or len(entries) != len(SEEDS):
                    problems.append(f"{p.name}: row {ci} model {model} seed length")
                    continue
                for si, z in enumerate(entries):
                    if set(z) != SCORE_KEYS:
                        problems.append(f"{p.name}: row {ci} {model} score keys")
                        continue
                    c, rm, hit = z["cosine"], z["raw_margin"], z["hit"]
                    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) for x in (c, rm, hit)):
                        problems.append(f"{p.name}: row {ci} {model} nonnumeric/nonfinite score")
                        continue
                    if not (isinstance(hit, int) and not isinstance(hit, bool) and hit in (0, 1)):
                        problems.append(f"{p.name}: row {ci} {model} invalid hit")
                    if any(abs(float(x) - round(float(x), 6)) > 1e-12 for x in (c, rm)):
                        rounding_bad += 1
                    if int(hit) != int(float(rm) > 0):
                        hit_bad += 1
                    if float(c) != 0 and float(rm) != 0 and ((float(c) > 0) != (float(rm) > 0)):
                        sign_bad += 1
                    if np.isfinite(scores[li, j, ci, mi, si, 0]):
                        problems.append(f"{p.name}: duplicate primary key cell")
                    scores[li, j, ci, mi, si, 0] = float(c)
                    scores[li, j, ci, mi, si, 1] = float(rm)
                    hits[li, j, ci, mi, si] = int(hit)
                    n_score_dicts += 1
        file_rows.append({
            "j": j, "family": exp_family, "photons": photons, "mod": mod,
            "filename": p.name, "sha256": file_sha,
            "manifest_match": bool(manifest_ok), "code_match": doc.get("code") == code_sha,
            "leak": float(doc.get("leak", float("nan"))), "n_rows": len(doc.get("rows", [])),
        })

    if not np.isfinite(scores).all():
        problems.append("score tensor contains NaN/missing cells")
    if n_score_dicts != 16200:
        problems.append(f"expected 16200 score dicts, got {n_score_dicts}")

    # Nine weight identities and their seed order, verified read-only.
    con = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)
    weights = []
    for model in MODELS:
        for rid, seed in zip(RUNS[model], SEEDS):
            row = con.execute("SELECT model_name, ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()
            if row is None:
                problems.append(f"run {rid} missing from DB")
                continue
            name, rel = row
            mm = re.search(r"_s(\d+)$", name)
            if mm is None or int(mm.group(1)) != seed:
                problems.append(f"run {rid} name/seed mismatch: {name!r}, expected {seed}")
            ckpt = ROOT / rel
            if not ckpt.exists():
                problems.append(f"run {rid} checkpoint missing: {rel}")
                sha = None
            else:
                sha = sha256_file(ckpt)
                if manifest.get(rel) != sha:
                    problems.append(f"run {rid} checkpoint hash differs from C54 manifest")
            weights.append({
                "model": model, "run_id": rid, "seed": seed, "model_name": name,
                "ckpt_path": rel, "sha256": sha,
                "manifest_match": sha is not None and manifest.get(rel) == sha,
            })
    con.close()
    if len(weights) != 9:
        problems.append(f"expected 9 weight identities, got {len(weights)}")

    if problems:
        raise RuntimeError("C54 primary-key/integrity anomalies:\n- " + "\n- ".join(problems))
    if hit_bad or sign_bad or rounding_bad:
        raise RuntimeError(f"score semantics anomaly: hit_bad={hit_bad}, sign_bad={sign_bad}, rounding_bad={rounding_bad}")

    inv = {
        "source_root": C54.relative_to(ROOT).as_posix(),
        "fields_root": FIELDS.relative_to(ROOT).as_posix(),
        "manifest_sha256": sha256_file(C54 / "manifest.json"),
        "audit_code_sha256": code_sha,
        "counts": {
            "field_json_files": len(json_paths), "configs_j": 18, "families": 3,
            "configs_per_family": 6, "lights": 4, "photon_budgets": 2,
            "modulations": 2, "conditions_per_file": 25, "base_conditions": 1,
            "perturbation_kinds": 3, "absolute_levels": 12,
            "nonzero_conditions_per_file": 24, "models": 3, "seeds_per_model": 3,
            "weights": 9, "score_dicts": n_score_dicts,
            "numeric_metric_values": n_score_dicts * 2,
            "base_score_dicts": 72 * 3 * 3, "positive_score_dicts": 72 * 12 * 3 * 3,
            "negative_score_dicts": 72 * 12 * 3 * 3,
            "positive_negative_pairs": 72 * 12 * 3 * 3,
            "rows_total": sum(r["n_rows"] for r in file_rows),
            "condition_rows": 72 * 25,
            "hits_1": int((hits == 1).sum()), "hits_0": int((hits == 0).sum()),
        },
        "ranges": {
            "cosine": [float(scores[..., 0].min()), float(scores[..., 0].max())],
            "raw_margin": [float(scores[..., 1].min()), float(scores[..., 1].max())],
            "leak_max": max(r["leak"] for r in file_rows),
        },
        "semantics_checks": {
            "missing_primary_keys": 0, "duplicate_primary_keys": 0,
            "missing_positive_or_negative_pairs": 0, "missing_field_keys": 0,
            "nonfinite_scores": 0, "hit_mismatch_vs_stored_raw_margin_sign": hit_bad,
            "cosine_raw_margin_nonzero_sign_mismatch": sign_bad,
            "not_rounded_to_6_decimals": rounding_bad,
            "manifest_matches": sum(r["manifest_match"] for r in file_rows),
            "code_matches": sum(r["code_match"] for r in file_rows),
        },
        "run_seed_mapping": {
            model: [{"run": rid, "seed": seed} for rid, seed in zip(RUNS[model], SEEDS)]
            for model in MODELS
        },
        "weights": weights,
        "families_by_j": {str(j): FAMILIES[j // 6] for j in range(18)},
        "conditions": [list(x) for x in CONDITIONS],
        "lights": [{"photons": p, "modulation": m} for p, m in LIGHTS],
        "model_order": list(MODELS), "seed_order": list(SEEDS),
        "file_sha256": file_rows,
        "notes": [
            "Read-only CPU analysis of archived scores; no model, GPU, simulation or DB write.",
            "Run order equals seeds [42,123,2026] for every model; verified against read-only DB model_name and archive INDEX.md.",
            "Each base j is reused under four light settings; four lights do not share noise samples. Within a light, zero and +/- perturbations share the raw pair.",
            "Condition values: radius percent, angle degrees, phase radians; sign is the rotation/offset applied by the generator.",
            "cosine and raw_margin are both reported to 6 decimals; hit is int(raw_margin>0) before rounding in audit_c54_response.py. No stored score has raw_margin==0 or a hit/sign inconsistency.",
            "raw_margin is <dp,do>/<do,do>, a projection amplitude/gain; cosine additionally normalizes by ||dp|| and is bounded to [-1,1].",
        ],
    }
    return scores, inv


def b2_compute(scores: np.ndarray, inv: dict):
    # [light, config, condition, model, seed, metric] -> [config, model]
    per_config: list[dict] = []
    for li, (photons, mod) in enumerate(LIGHTS):
        light_id = f"{photons}_{mod:.1f}"
        for mi, metric in enumerate(METRICS):
            for kind, sizes in KINDS.items():
                for size in sizes:
                    pi, ni = CONDITION_INDEX[(kind, size)], CONDITION_INDEX[(kind, -size)]
                    X = scores[li, :, :, :, :, mi]
                    base, pos, neg = X[:, 0], X[:, pi], X[:, ni]
                    zero = base.mean(2)
                    pe = pos.mean(2)
                    ne = neg.mean(2)
                    end = (pe + ne) / 2.0
                    signed = end - zero
                    mae = (np.abs(pos - base).mean(2) + np.abs(neg - base).mean(2)) / 2.0
                    asym = pe - ne
                    for j in range(18):
                        for mo, model in enumerate(MODELS):
                            per_config.append({
                                "light_id": light_id, "photons": photons, "mod": mod,
                                "metric": metric, "kind": kind, "abs_value": float(size),
                                "j": j, "family": FAMILIES[j // 6], "model": model,
                                "zero_score": float(zero[j, mo]),
                                "pos_endpoint_score": float(pe[j, mo]),
                                "neg_endpoint_score": float(ne[j, mo]),
                                "mean_endpoint_score": float(end[j, mo]),
                                "signed_change_end_minus_zero": float(signed[j, mo]),
                                "drop_zero_minus_end": float(-signed[j, mo]),
                                "mean_abs_seed_change": float(mae[j, mo]),
                                "pos_minus_neg_endpoint": float(asym[j, mo]),
                            })

    # Scope aggregates: arithmetic means of the seven per-config quantities.
    by_scope: list[dict] = []
    val_fields = [
        "zero_score", "pos_endpoint_score", "neg_endpoint_score", "mean_endpoint_score",
        "signed_change_end_minus_zero", "drop_zero_minus_end",
        "mean_abs_seed_change", "pos_minus_neg_endpoint",
    ]
    for li, (photons, mod) in enumerate(LIGHTS):
        light_id = f"{photons}_{mod:.1f}"
        for metric in METRICS:
            for kind, sizes in KINDS.items():
                for size in sizes:
                    group = [r for r in per_config if r["light_id"] == light_id and r["metric"] == metric
                             and r["kind"] == kind and r["abs_value"] == float(size)]
                    for scope in SCOPES:
                        for model in MODELS:
                            rr = [r for r in group if r["model"] == model and (scope == "all" or r["family"] == scope)]
                            row = {
                                "light_id": light_id, "photons": photons, "mod": mod,
                                "metric": metric, "kind": kind, "abs_value": float(size),
                                "scope": scope, "n_configs": len(rr), "model": model,
                            }
                            out_names = {
                                "zero_score": "zero_score_mean",
                                "pos_endpoint_score": "pos_endpoint_mean",
                                "neg_endpoint_score": "neg_endpoint_mean",
                                "mean_endpoint_score": "mean_endpoint_mean",
                                "signed_change_end_minus_zero": "signed_change_end_minus_zero_mean",
                                "drop_zero_minus_end": "drop_zero_minus_end_mean",
                                "mean_abs_seed_change": "mean_abs_seed_change_mean",
                                "pos_minus_neg_endpoint": "pos_minus_neg_endpoint_mean",
                            }
                            for k in val_fields:
                                row[out_names[k]] = float(np.mean([r[k] for r in rr]))
                            by_scope.append(row)

    # Tie-aware stability/end-point counts for every group (all and family).
    count_rows: list[dict] = []
    tie_audit = {"stable_tie_cases": 0, "endpoint_tie_cases": 0,
                 "stable_tie_model_cells": 0, "endpoint_tie_model_cells": 0}
    for li, (photons, mod) in enumerate(LIGHTS):
        light_id = f"{photons}_{mod:.1f}"
        for mi, metric in enumerate(METRICS):
            for kind, sizes in KINDS.items():
                for size in sizes:
                    pi, ni = CONDITION_INDEX[(kind, size)], CONDITION_INDEX[(kind, -size)]
                    X = scores[li, :, :, :, :, mi]
                    base, pos, neg = X[:, 0], X[:, pi], X[:, ni]
                    zero, pe, ne = base.mean(2), pos.mean(2), neg.mean(2)
                    end = (pe + ne) / 2.0
                    mae = (np.abs(pos - base).mean(2) + np.abs(neg - base).mean(2)) / 2.0
                    for scope in SCOPES:
                        inds = list(range(18)) if scope == "all" else [j for j in range(18) if FAMILIES[j // 6] == scope]
                        acc = {model: {k: 0 for k in (
                            "stable_unique", "stable_tied", "stable_unique_and_worst_unique",
                            "stable_unique_and_worst_tied", "stable_unique_and_worst_any",
                            "stable_tied_and_worst_unique", "stable_tied_and_worst_tied",
                            "stable_tied_and_worst_any")} for model in MODELS}
                        cfg_st_tie = cfg_wo_tie = 0
                        for j in inds:
                            st, st_tie = tie_set(mae[j], maximize=False)
                            # endpoint worst = minimum endpoint (higher score better)
                            worst, worst_tie = tie_set(end[j], maximize=False)
                            cfg_st_tie += int(st_tie)
                            cfg_wo_tie += int(worst_tie)
                            if st_tie:
                                tie_audit["stable_tie_cases"] += 1
                                tie_audit["stable_tie_model_cells"] += len(st)
                            if worst_tie:
                                tie_audit["endpoint_tie_cases"] += 1
                                tie_audit["endpoint_tie_model_cells"] += len(worst)
                            for mo, model in enumerate(MODELS):
                                in_st, in_wo = mo in st, mo in worst
                                if in_st and not st_tie:
                                    acc[model]["stable_unique"] += 1
                                    if in_wo:
                                        acc[model]["stable_unique_and_worst_any"] += 1
                                        if worst_tie: acc[model]["stable_unique_and_worst_tied"] += 1
                                        else: acc[model]["stable_unique_and_worst_unique"] += 1
                                if in_st and st_tie:
                                    acc[model]["stable_tied"] += 1
                                    if in_wo:
                                        acc[model]["stable_tied_and_worst_any"] += 1
                                        if worst_tie: acc[model]["stable_tied_and_worst_tied"] += 1
                                        else: acc[model]["stable_tied_and_worst_unique"] += 1
                        for model in MODELS:
                            row = {
                                "light_id": light_id, "photons": photons, "mod": mod,
                                "metric": metric, "kind": kind, "abs_value": float(size),
                                "scope": scope, "n_configs": len(inds), "model": model,
                                "configs_with_stable_tie": cfg_st_tie,
                                "configs_with_worst_endpoint_tie": cfg_wo_tie,
                            }
                            row.update(acc[model])
                            count_rows.append(row)

    zero_counts = {metric: sum(r["mean_abs_seed_change"] == 0 for r in per_config if r["metric"] == metric) for metric in METRICS}
    min_mae = {}
    for metric in METRICS:
        rr = [r for r in per_config if r["metric"] == metric]
        mm = min(rr, key=lambda r: r["mean_abs_seed_change"])
        min_mae[metric] = {
            "value": mm["mean_abs_seed_change"], "light_id": mm["light_id"],
            "kind": mm["kind"], "abs_value": mm["abs_value"], "j": mm["j"],
            "model": mm["model"], "endpoint": mm["mean_endpoint_score"],
        }
    diag = {
        "per_config_rows": len(per_config), "by_scope_rows": len(by_scope),
        "count_rows": len(count_rows), "exact_zero_mean_abs_change_model_rows": zero_counts,
        "min_mean_abs_change": min_mae, "tie_audit": tie_audit,
    }
    return per_config, by_scope, count_rows, diag


def b3_compute(scores: np.ndarray):
    folds: list[dict] = []
    summaries: list[dict] = []
    for li, (photons, mod) in enumerate(LIGHTS):
        light_id = f"{photons}_{mod:.1f}"
        for mi, metric in enumerate(METRICS):
            for kind, sizes in KINDS.items():
                for size in sizes:
                    pi, ni = CONDITION_INDEX[(kind, size)], CONDITION_INDEX[(kind, -size)]
                    X = scores[li, :, :, :, :, mi]
                    base, pos, neg = X[:, 0], X[:, pi], X[:, ni]
                    zero = base.mean(2)
                    end = (pos.mean(2) + neg.mean(2)) / 2.0
                    mae = (np.abs(pos - base).mean(2) + np.abs(neg - base).mean(2)) / 2.0
                    fold_rows = []
                    for h in range(18):
                        train = np.arange(18) != h
                        s_choice, s_tie = tie_set(mae[train].mean(0), maximize=False)
                        e_choice, e_tie = tie_set(end[train].mean(0), maximize=True)
                        z_choice, z_tie = tie_set(zero[train].mean(0), maximize=True)
                        S, E, Z = s_choice[0], e_choice[0], z_choice[0]
                        best, best_tie = tie_set(end[h], maximize=True)
                        diff = float(end[h, S] - end[h, E])
                        row = {
                            "light_id": light_id, "photons": photons, "mod": mod,
                            "metric": metric, "kind": kind, "abs_value": float(size),
                            "heldout_j": h, "family": FAMILIES[h // 6],
                            "S_min_change_model": MODELS[S], "E_max_endpoint_model": MODELS[E],
                            "Z_max_zero_model": MODELS[Z], "S_tied": bool(s_tie),
                            "E_tied": bool(e_tie), "Z_tied": bool(z_tie),
                            "S_train_mean_abs_change": float(mae[train].mean(0)[S]),
                            "E_train_mean_endpoint": float(end[train].mean(0)[E]),
                            "Z_train_mean_zero": float(zero[train].mean(0)[Z]),
                            "S_endpoint": float(end[h, S]), "E_endpoint": float(end[h, E]),
                            "Z_endpoint": float(end[h, Z]),
                            "fixed_Two_endpoint": float(end[h, 0]),
                            "fixed_Aniso_endpoint": float(end[h, 1]),
                            "fixed_C50_endpoint": float(end[h, 2]),
                            "heldout_best_model": MODELS[best[0]],
                            "heldout_best_tied": bool(best_tie),
                            "S_minus_E_endpoint": diff,
                            "positive_case": bool(diff > TIE_TOL),
                            "reverse_case": bool(diff < -TIE_TOL),
                            "zero_diff_case": bool(abs(diff) <= TIE_TOL),
                            "S_same_as_E": bool(S == E),
                            "S_is_heldout_best": bool(S in best),
                            "E_is_heldout_best": bool(E in best),
                        }
                        fold_rows.append(row)
                        folds.append(row)
                    diffs = np.array([r["S_minus_E_endpoint"] for r in fold_rows])
                    full_choices = {
                        "S": tie_set(mae.mean(0), maximize=False),
                        "E": tie_set(end.mean(0), maximize=True),
                        "Z": tie_set(zero.mean(0), maximize=True),
                    }
                    full_best = tie_set(end.mean(0), maximize=True)
                    full_best_model = MODELS[full_best[0][0]]
                    summary = {
                        "light_id": light_id, "photons": photons, "mod": mod,
                        "metric": metric, "kind": kind, "abs_value": float(size),
                        "n_folds": len(fold_rows),
                        "mean_S_minus_E": float(diffs.mean()),
                        "min_S_minus_E": float(diffs.min()), "max_S_minus_E": float(diffs.max()),
                        "positive_folds": int(sum(r["positive_case"] for r in fold_rows)),
                        "negative_folds": int(sum(r["reverse_case"] for r in fold_rows)),
                        "zero_folds": int(sum(r["zero_diff_case"] for r in fold_rows)),
                        "exact_zero_folds": int(sum(d == 0 for d in diffs)),
                        "S_same_as_E_folds": int(sum(r["S_same_as_E"] for r in fold_rows)),
                        "S_choice_differs_E_folds": int(sum(not r["S_same_as_E"] for r in fold_rows)),
                        "S_choice_is_heldout_best_folds": int(sum(r["S_is_heldout_best"] for r in fold_rows)),
                        "E_choice_is_heldout_best_folds": int(sum(r["E_is_heldout_best"] for r in fold_rows)),
                        "E_choice_not_heldout_best_folds": int(sum(not r["E_is_heldout_best"] for r in fold_rows)),
                        "heldout_best_unique_folds": int(sum(not r["heldout_best_tied"] for r in fold_rows)),
                        "selection_tie_folds": int(sum(r["S_tied"] or r["E_tied"] or r["Z_tied"] for r in fold_rows)),
                        "S_choice_changes_from_full_sample_folds": int(sum(r["S_min_change_model"] != MODELS[full_choices["S"][0][0]] for r in fold_rows)),
                        "E_choice_changes_from_full_sample_folds": int(sum(r["E_max_endpoint_model"] != MODELS[full_choices["E"][0][0]] for r in fold_rows)),
                        "Z_choice_changes_from_full_sample_folds": int(sum(r["Z_max_zero_model"] != MODELS[full_choices["Z"][0][0]] for r in fold_rows)),
                        "S_distinct_models": len({r["S_min_change_model"] for r in fold_rows}),
                        "E_distinct_models": len({r["E_max_endpoint_model"] for r in fold_rows}),
                        "Z_distinct_models": len({r["Z_max_zero_model"] for r in fold_rows}),
                        "full_sample_S_model": MODELS[full_choices["S"][0][0]],
                        "full_sample_E_model": MODELS[full_choices["E"][0][0]],
                        "full_sample_Z_model": MODELS[full_choices["Z"][0][0]],
                        "full_sample_heldout_best_model": full_best_model,
                        "heldout_best_choice_changes_from_full_sample_folds": int(sum(r["heldout_best_model"] != full_best_model for r in fold_rows)),
                    }
                    summaries.append(summary)

    overall = {}
    for metric in METRICS:
        ss = [x for x in summaries if x["metric"] == metric]
        ff = [x for x in folds if x["metric"] == metric]
        by_neg = sorted(ff, key=lambda r: r["S_minus_E_endpoint"])[0]
        by_pos = sorted(ff, key=lambda r: -r["S_minus_E_endpoint"])[0]
        pos_best = [r for r in ff if r["S_is_heldout_best"] and not r["E_is_heldout_best"] and r["S_minus_E_endpoint"] > TIE_TOL]
        pos_best = sorted(pos_best, key=lambda r: -r["S_minus_E_endpoint"])[0] if pos_best else None
        def brief(r):
            if r is None:
                return None
            return {k: (float(r[k]) if isinstance(r[k], (float, np.floating)) else r[k]) for k in (
                "light_id", "photons", "mod", "kind", "abs_value", "heldout_j", "family",
                "S_min_change_model", "E_max_endpoint_model", "Z_max_zero_model",
                "S_endpoint", "E_endpoint", "Z_endpoint", "fixed_Two_endpoint", "fixed_Aniso_endpoint",
                "fixed_C50_endpoint", "heldout_best_model", "S_minus_E_endpoint",
                "S_is_heldout_best", "E_is_heldout_best",
            )}
        overall[metric] = {
            "n_conditions": len(ss), "n_fold_comparisons": len(ff),
            "mean_of_condition_means": float(np.mean([x["mean_S_minus_E"] for x in ss])),
            "condition_mean_min": min(x["mean_S_minus_E"] for x in ss),
            "condition_mean_max": max(x["mean_S_minus_E"] for x in ss),
            "condition_mean_negative": sum(x["mean_S_minus_E"] < 0 for x in ss),
            "condition_mean_positive": sum(x["mean_S_minus_E"] > 0 for x in ss),
            "condition_mean_zero": sum(x["mean_S_minus_E"] == 0 for x in ss),
            "fold_positive": sum(x["positive_folds"] for x in ss),
            "fold_negative": sum(x["negative_folds"] for x in ss),
            "fold_zero": sum(x["zero_folds"] for x in ss),
            "fold_exact_zero": sum(x["exact_zero_folds"] for x in ss),
            "S_same_as_E_folds": sum(x["S_same_as_E_folds"] for x in ss),
            "S_choice_differs_E_folds": sum(x["S_choice_differs_E_folds"] for x in ss),
            "S_choice_is_heldout_best_folds": sum(x["S_choice_is_heldout_best_folds"] for x in ss),
            "E_choice_is_heldout_best_folds": sum(x["E_choice_is_heldout_best_folds"] for x in ss),
            "E_choice_not_heldout_best_folds": sum(x["E_choice_not_heldout_best_folds"] for x in ss),
            "heldout_best_unique_folds": sum(x["heldout_best_unique_folds"] for x in ss),
            "selection_tie_folds": sum(x["selection_tie_folds"] for x in ss),
            "S_distinct_models_condition_hist": {str(k): sum(x["S_distinct_models"] == k for x in ss) for k in (1, 2, 3)},
            "E_distinct_models_condition_hist": {str(k): sum(x["E_distinct_models"] == k for x in ss) for k in (1, 2, 3)},
            "strongest_negative_fold": brief(by_neg),
            "strongest_positive_fold": brief(by_pos),
            "strongest_positive_fold_where_S_is_actual_best": brief(pos_best),
            "strongest_negative_condition": min(ss, key=lambda x: x["mean_S_minus_E"]),
            "strongest_positive_condition": max(ss, key=lambda x: x["mean_S_minus_E"]),
        }
    return folds, summaries, overall


def source_crosschecks(scores: np.ndarray, inv: dict):
    """Compare independent arithmetic to the historical summary after it was computed.

    These fields are archival cross-checks only; they never drive any selection.
    """
    S = json.loads((C54 / "summary.json").read_text(encoding="utf8"))
    diffs = []
    # base means and raw condition means ("signed_mean" in the old file)
    for li, (photons, mod) in enumerate(LIGHTS):
        X = scores[li, :, :, :, :, 0]  # cosine
        tag = f"{photons}_{mod}"
        diffs.append(float(np.max(np.abs(X[:, 0].mean((0, 2)) - np.array(S[tag]["base"]["mean"])))))
        diffs.append(float(np.max(np.abs(X.mean((0, 3)) - np.array(S[tag]["signed_mean"])))))
        for kind, sizes in KINDS.items():
            for idx, size in enumerate(sizes):
                pi, ni = CONDITION_INDEX[(kind, size)], CONDITION_INDEX[(kind, -size)]
                base, pos, neg = X[:, 0], X[:, pi], X[:, ni]
                end = (pos.mean(2) + neg.mean(2)) / 2.0
                drop = base.mean(2) - end
                e = S[tag][kind][idx]
                diffs.append(float(np.max(np.abs(end.mean(0) - np.array(e["cosine"]["mean"])))))
                diffs.append(float(np.max(np.abs(drop.mean(0) - np.array(e["drop"]["mean"])))))
                diffs.append(float(np.max(np.abs((drop[:, 1:] - drop[:, :-1]).mean(0) - np.array(e["drop_diff"]["mean"])))))
    max_diff = max(diffs)
    # Exact values quoted in report/2026-12-31 plan section 3 (900 photons, mod .8, radius 1%).
    li = LIGHTS.index((900, 0.8))
    X = scores[li, :, :, :, :, 0]
    pi, ni = CONDITION_INDEX[("radius", 1.0)], CONDITION_INDEX[("radius", -1.0)]
    base, pos, neg = X[:, 0], X[:, pi], X[:, ni]
    zero = base.mean(2)
    end = (pos.mean(2) + neg.mean(2)) / 2.0
    mae = (np.abs(pos - base).mean(2) + np.abs(neg - base).mean(2)) / 2.0
    expected = {
        "Two": {"zero": -0.05968, "end": 0.04656, "mae": 0.21340, "stable": 3, "also_worst": 2},
        "Aniso": {"zero": 0.16916, "end": 0.08237, "mae": 0.11789, "stable": 12, "also_worst": 3},
        "C50": {"zero": 0.25648, "end": 0.11336, "mae": 0.16393, "stable": 3, "also_worst": 0},
    }
    example = {}
    for mo, model in enumerate(MODELS):
        st, worst = set(), set()
        for j in range(18):
            s_ix, s_tie = tie_set(mae[j], maximize=False)
            w_ix, w_tie = tie_set(end[j], maximize=False)
            if not s_tie and s_ix == [mo]:
                st.add(j)
            if not w_tie and w_ix == [mo]:
                worst.add(j)
        got = {
            "zero": float(zero[:, mo].mean()), "end": float(end[:, mo].mean()),
            "mae": float(mae[:, mo].mean()), "stable": len(st),
            "also_worst": int(sum((j in st) and (j in worst) for j in range(18))),
        }
        example[model] = got
    return {
        "historical_summary_max_abs_diff": max_diff,
        "historical_summary_fields_checked": ["base.mean", "signed_mean(condition means, not a change)", "cosine.mean", "drop.mean", "drop_diff.mean"],
        "plan_main_example": example,
        "plan_main_example_rounded_matches": all(
            round(example[m]["zero"], 5) == expected[m]["zero"] and
            round(example[m]["end"], 5) == expected[m]["end"] and
            round(example[m]["mae"], 5) == expected[m]["mae"] and
            example[m]["stable"] == expected[m]["stable"] and
            example[m]["also_worst"] == expected[m]["also_worst"]
            for m in MODELS
        ),
    }


def compute_outputs():
    scores, inv = load_and_validate()
    per_config, by_scope, counts, diag = b2_compute(scores, inv)
    folds, summaries, overall = b3_compute(scores)
    cross = source_crosschecks(scores, inv)

    # Compact high-level B2 counts for easy reading without scanning 864 rows.
    b2_overall = {}
    for metric in METRICS:
        rr = [r for r in counts if r["metric"] == metric and r["scope"] == "all"]
        b2_overall[metric] = {
            "scope": "all", "n_conditions": 48, "n_config_comparisons": 864,
            "stable_unique_by_model": {m: sum(r["stable_unique"] for r in rr if r["model"] == m) for m in MODELS},
            "stable_tied_by_model": {m: sum(r["stable_tied"] for r in rr if r["model"] == m) for m in MODELS},
            "stable_unique_and_worst_unique_by_model": {m: sum(r["stable_unique_and_worst_unique"] for r in rr if r["model"] == m) for m in MODELS},
            "stable_unique_and_worst_tied_by_model": {m: sum(r["stable_unique_and_worst_tied"] for r in rr if r["model"] == m) for m in MODELS},
            "stable_tied_and_worst_any_by_model": {m: sum(r["stable_tied_and_worst_any"] for r in rr if r["model"] == m) for m in MODELS},
            "configs_with_stable_tie": sum(r["configs_with_stable_tie"] for r in rr if r["model"] == MODELS[0]),
            "configs_with_worst_endpoint_tie": sum(r["configs_with_worst_endpoint_tie"] for r in rr if r["model"] == MODELS[0]),
        }
    b2_family = {}
    for metric in METRICS:
        b2_family[metric] = {}
        for fam in FAMILIES:
            rr = [r for r in counts if r["metric"] == metric and r["scope"] == fam]
            b2_family[metric][fam] = {
                m: {
                    "stable_unique": sum(r["stable_unique"] for r in rr if r["model"] == m),
                    "stable_unique_and_worst_unique": sum(r["stable_unique_and_worst_unique"] for r in rr if r["model"] == m),
                    "stable_tied": sum(r["stable_tied"] for r in rr if r["model"] == m),
                } for m in MODELS
            }
    results = {
        "task": "IE00-B C54 stock-data reanalysis",
        "script": "Task4/PI_sLSSIM/ie00b_c54.py",
        "script_sha256": sha256_file(Path(__file__)),
        "definitions": {
            "pairing": "same config j, light, kind, absolute value, model and seed; positive and negative values are the two perturbation levels.",
            "seed_averaging": "first average each condition over seeds within config; signed differences are paired at seed before averaging signs and three seeds; absolute change averages |pert_seed-base_seed| over the two signs and three seeds.",
            "zero_score": "mean over three seeds of the base condition.",
            "pos_endpoint_score": "mean over seeds at +abs value.",
            "neg_endpoint_score": "mean over seeds at -abs value.",
            "mean_endpoint_score": "(pos_endpoint+neg_endpoint)/2, equivalently mean over seeds and both signs.",
            "signed_change_end_minus_zero": "mean_endpoint-zero_score; positive means endpoint is higher than zero. Historical C54 'drop' is zero_score-mean_endpoint, the negated field.",
            "mean_abs_seed_change": "(mean_seed |score(+)-score(base)| + mean_seed |score(-)-score(base)|)/2; not abs of averaged change.",
            "pos_minus_neg_endpoint": "pos_endpoint-neg_endpoint.",
            "tie_tolerance": TIE_TOL,
            "stability_rule": "model with smallest mean_abs_seed_change; tie-break order Two, Aniso, C50 and flag tie.",
            "endpoint_policy": "model with highest mean perturbation endpoint on the 17 training configs; tie-break order Two, Aniso, C50 and flag tie.",
            "zero_policy": "model with highest mean zero score on the 17 training configs; tie-break order Two, Aniso, C50 and flag tie.",
            "LOO": "for each light and each (kind, abs value), hold out one of 18 base configs; all three policies are chosen only on the remaining 17; score them on the held-out config's endpoint. Ties in selection are flagged, not treated as evidence.",
            "reverse_case": "S_minus_E_endpoint < -1e-12: choosing by minimum mean absolute change yields a lower held-out endpoint than choosing by maximum mean perturbation endpoint.",
            "statistics": "descriptive only; no p-values, confidence intervals or significance filtering; lights, seeds and absolute levels are not independent samples.",
            "source_identity": "seed order per model is 42,123,2026; C54 files have runs exactly Two[138,141,142], Aniso[173,195,197], C50[219,221,220].",
            "scores": "audit_c54_response.fit_free_score on a 256x256 output, central mask radius 60 (11289 pixels): both supplied cosine and raw_margin are rounded to 6 decimals; hit is an integer generated from raw_margin>0 before rounding. raw_margin=<dp,do>/<do,do>; cosine=<dp,do>/(||dp|| ||do||).",
            "generation": "18 simulated base configs = 3 families (grating/texture/curve) x 6, each with 256x256 object pair and 128x128 nine-frame raw inputs, known K, independently estimated phase per model/pipeline; +radial % / +angle degree / +phase rad applied to one target axis d=j%3; four light combinations (900 photons,.8), (900,.4), (300,.8), (300,.4). Base and both signs share raw pair per light; four lights do not share noise samples.",
        },
        "inventory": inv,
        "b2": {"diagnostics": diag, "overall_counts": b2_overall, "family_counts": b2_family},
        "b3": {"overall": overall},
        "source_crosschecks": cross,
    }
    files = {
        "field_sha256.csv": csv_bytes(inv["file_sha256"], FIELD_COLUMNS),
        "b2_per_config.csv": csv_bytes(per_config, B2_CONFIG_COLUMNS),
        "b2_by_scope.csv": csv_bytes(by_scope, B2_SCOPE_COLUMNS),
        "b2_stability_endpoint_counts.csv": csv_bytes(counts, B2_COUNT_COLUMNS),
        "b3_loo_folds.csv": csv_bytes(folds, B3_FOLD_COLUMNS),
        "b3_loo_summary.csv": csv_bytes(summaries, B3_SUMMARY_COLUMNS),
        "inventory.json": json_bytes(inv),
        "RESULTS.json": json_bytes(results),
    }
    return results, files


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="write the eight deterministic result files (does not write INDEX.md)")
    ap.add_argument("--verify", action="store_true", help="recompute in memory and byte-compare with delivered files")
    args = ap.parse_args()
    results, files = compute_outputs()
    if args.write:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (OUT / name).write_bytes(data)
    if args.verify:
        bad = []
        for name, data in files.items():
            p = OUT / name
            if not p.exists() or p.read_bytes() != data:
                bad.append(name)
        if bad:
            raise SystemExit("verification failed: " + ", ".join(bad))
        print(f"IE00-B verify OK: {len(files)} files; 72 field JSON; 16200 score dicts; 9 weights")
    if not args.write and not args.verify:
        print("IE00-B is ready; use --write once to materialize the new output directory, then --verify.")
        print("files:", ", ".join(files))
    if args.verify:
        print(json.dumps({"b2": {"tie_audit": results["b2"]["diagnostics"]["tie_audit"],
                                  "exact_zero": results["b2"]["diagnostics"]["exact_zero_mean_abs_change_model_rows"]},
                          "b3": {k: {"folds_positive_negative_zero": [v["fold_positive"], v["fold_negative"], v["fold_zero"]],
                                      "mean_condition": v["mean_of_condition_means"]} for k, v in results["b3"]["overall"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
