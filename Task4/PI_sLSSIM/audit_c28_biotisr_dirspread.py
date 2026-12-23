"""
C28 Minor Fix 2: Direct Read-Only Measurement of Directional Intensity Spread on BioTISR 54.

Uses the exact same formula as audit_c28_mechanism.py:
  - dir_spread_mean = (max(dc_d) - min(dc_d)) / mean(dc_d)
  - dir_spread_max  = (max(dc_d) - min(dc_d)) / max(dc_d)
on all 54 unique external BioTISR fields (excluding duplicate Cell_054).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BIOTISR_RAW = PROJECT_ROOT / "datasets" / "Task4" / "external_biotisr" / "raw"
OUT_JSON = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c28_biotisr_dirspread.json"


def main():
    files = sorted([p for p in BIOTISR_RAW.glob("*.tif") if "Cell_054" not in p.name])
    rows = []
    for p in files:
        raw = tifffile.imread(str(p)).astype(np.float64)
        dc_means = np.array([raw[o * 3 : (o + 1) * 3].mean() for o in range(3)], dtype=np.float64)
        ds_mean = float((dc_means.max() - dc_means.min()) / (dc_means.mean() + 1e-8))
        ds_max = float((dc_means.max() - dc_means.min()) / (dc_means.max() + 1e-8))
        rows.append({"file": p.name, "dir_spread_mean": round(ds_mean, 5), "dir_spread_max": round(ds_max, 5)})

    dsm = np.array([r["dir_spread_mean"] for r in rows], dtype=np.float64)
    dsx = np.array([r["dir_spread_max"] for r in rows], dtype=np.float64)

    summary = {
        "n_fields": len(rows),
        "dir_spread_mean": {
            "mean": round(float(dsm.mean()), 4),
            "median": round(float(np.median(dsm)), 4),
            "min": round(float(dsm.min()), 4),
            "max": round(float(dsm.max()), 4),
            "p90": round(float(np.percentile(dsm, 90)), 4),
        },
        "dir_spread_max": {
            "mean": round(float(dsx.mean()), 4),
            "median": round(float(np.median(dsx)), 4),
            "min": round(float(dsx.min()), 4),
            "max": round(float(dsx.max()), 4),
            "p90": round(float(np.percentile(dsx, 90)), 4),
        },
        "biosr4_ref_dir_spread_mean": {
            "CCPs": 0.0258,
            "ER": 0.0880,
            "Factin": 0.0911,
            "Microtubules": 0.2708,
        },
        "fields": rows,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"BioTISR (n={len(rows)} unique fields):")
    print(f"  dir_spread_mean: mean={summary['dir_spread_mean']['mean']:.4f}, "
          f"median={summary['dir_spread_mean']['median']:.4f}, "
          f"max={summary['dir_spread_mean']['max']:.4f}, p90={summary['dir_spread_mean']['p90']:.4f}")
    print(f"  dir_spread_max : mean={summary['dir_spread_max']['mean']:.4f}, "
          f"median={summary['dir_spread_max']['median']:.4f}, "
          f"max={summary['dir_spread_max']['max']:.4f}, p90={summary['dir_spread_max']['p90']:.4f}")


if __name__ == "__main__":
    main()
