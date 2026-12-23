"""
C27 BioSR 4-Structure Dataset Builder & Physical Diagnostic Scan.

Builds datasets/Task4/biosr4/{train,val}/{raw,gt}:
  - CCPs:         46 train cells (levels 02,05,08 -> 138) + 8 val cells (level_04) [NTFS hardlinks]
  - Microtubules: 47 train cells (levels 02,05,08 -> 141) + 8 val cells (level_04) [NTFS hardlinks]
  - ER:           58 train cells (Cell_001..058, levels 02,04,06 -> 174) + 10 val cells (Cell_059..068, level_04)
  - F-actin:      43 train cells (Cell_001..043, levels 02,05,08 -> 129) + 8 val cells (Cell_044..051, level_04)
Total: 582 train pairs, 34 val fields (strict cell-level split, zero leakage).

Also runs a physical diagnostic scan on all 34 val fields:
  - Directional DC intensity spread (max-min)/mean across the 3 SIM orientations
  - Dominant carrier radius |k| (cycles/px on 1004x1004 HR grid)
  - Mean AC modulation coherence from BlindDemodGatedStem
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from c25_demod_stem import compute_blind_demod_gated_9ch


def read_mrc(path: Path) -> np.ndarray:
    """Read MRC 2014 file (supports mode 1=int16, 2=float32, 6=uint16)."""
    with open(path, "rb") as fp:
        hdr = struct.unpack("<10i", fp.read(40))
        nx, ny, nz, mode = hdr[0], hdr[1], hdr[2], hdr[3]
        fp.seek(92)
        next_bytes = struct.unpack("<i", fp.read(4))[0]
        fp.seek(1024 + next_bytes)
        dtype_map = {0: np.int8, 1: np.int16, 2: np.float32, 6: np.uint16}
        if mode not in dtype_map:
            raise ValueError(f"Unsupported MRC mode {mode} in {path}")
        dtype = dtype_map[mode]
        arr = np.fromfile(fp, dtype=dtype, count=nx * ny * nz)
    arr = arr.reshape((nz, ny, nx))
    if nz == 1:
        arr = arr[0]
    return arr


def to_uint16_gt(arr: np.ndarray) -> np.ndarray:
    """Normalize GT to uint16 [0, 65535] matching existing Task4 BioSR GT format."""
    if arr.dtype == np.uint16 and arr.max() > 10000:
        return arr
    f = arr.astype(np.float32)
    f = np.maximum(f, 0.0)
    mx = float(f.max())
    if mx > 0:
        f = f / mx * 65535.0
    return np.clip(np.round(f), 0, 65535).astype(np.uint16)


def safe_hardlink(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def build_biosr4() -> Dict[str, int]:
    t4 = PROJECT_ROOT / "datasets" / "Task4"
    src_all = t4 / "BioSR_All"
    out_root = t4 / "biosr4"
    for split in ("train", "val"):
        (out_root / split / "raw").mkdir(parents=True, exist_ok=True)
        (out_root / split / "gt").mkdir(parents=True, exist_ok=True)

    counts = {"train_CCPs": 0, "train_MT": 0, "train_ER": 0, "train_Factin": 0,
              "val_CCPs": 0, "val_MT": 0, "val_ER": 0, "val_Factin": 0}

    # 1. Hardlink CCPs and Microtubules from existing Task4/{train,val}
    for split in ("train", "val"):
        for p in sorted((t4 / split / "raw").glob("*.tif")):
            if p.name.startswith("CCPs_") or p.name.startswith("Microtubules_"):
                gt_src = t4 / split / "gt" / p.name
                if not gt_src.exists():
                    continue
                safe_hardlink(p, out_root / split / "raw" / p.name)
                safe_hardlink(gt_src, out_root / split / "gt" / p.name)
                key = f"{split}_CCPs" if p.name.startswith("CCPs_") else f"{split}_MT"
                counts[key] += 1

    # 2. Convert ER (Cell_001..058 train levels 02,04,06; Cell_059..068 val level_04)
    er_root = src_all / "ER"
    for idx in range(1, 69):
        cell_name = f"Cell_{idx:03d}"
        cdir = er_root / cell_name
        if not cdir.exists():
            continue
        if idx <= 58:
            split, levels = "train", ["level_02", "level_04", "level_06"]
        else:
            split, levels = "val", ["level_04"]
        for lv in levels:
            raw_mrc = cdir / "RawSIMData" / f"RawSIMData_{lv}.mrc"
            gt_mrc = cdir / "GTSIM" / f"GTSIM_{lv}.mrc"
            if not raw_mrc.exists() or not gt_mrc.exists():
                continue
            fname = f"ER_{cell_name}_{lv}.tif"
            dst_raw = out_root / split / "raw" / fname
            dst_gt = out_root / split / "gt" / fname
            if not dst_raw.exists():
                raw_arr = read_mrc(raw_mrc).astype(np.uint16)
                tifffile.imwrite(str(dst_raw), raw_arr)
            if not dst_gt.exists():
                gt_arr = to_uint16_gt(read_mrc(gt_mrc))
                tifffile.imwrite(str(dst_gt), gt_arr)
            counts[f"{split}_ER"] += 1

    # 3. Convert F-actin (Cell_001..043 train levels 02,05,08; Cell_044..051 val level_04)
    fa_root = src_all / "F-actin"
    for idx in range(1, 52):
        cell_name = f"Cell_{idx:03d}"
        cdir = fa_root / cell_name
        if not cdir.exists():
            continue
        if idx <= 43:
            split, levels = "train", ["level_02", "level_05", "level_08"]
        else:
            split, levels = "val", ["level_04"]
        gt_mrc = cdir / "SIM_gt.mrc"
        if not gt_mrc.exists():
            continue
        gt_arr_cached = None
        for lv in levels:
            raw_mrc = cdir / f"RawSIMData_{lv}.mrc"
            if not raw_mrc.exists():
                continue
            fname = f"Factin_{cell_name}_{lv}.tif"
            dst_raw = out_root / split / "raw" / fname
            dst_gt = out_root / split / "gt" / fname
            if not dst_raw.exists():
                raw_arr = read_mrc(raw_mrc).astype(np.uint16)
                tifffile.imwrite(str(dst_raw), raw_arr)
            if not dst_gt.exists():
                if gt_arr_cached is None:
                    gt_arr_cached = to_uint16_gt(read_mrc(gt_mrc))
                tifffile.imwrite(str(dst_gt), gt_arr_cached)
            counts[f"{split}_Factin"] += 1

    return counts


def run_physics_scan() -> Dict[str, dict]:
    val_raw_dir = PROJECT_ROOT / "datasets" / "Task4" / "biosr4" / "val" / "raw"

    per_struct: Dict[str, List[dict]] = {"CCPs": [], "ER": [], "Factin": [], "Microtubules": []}
    for p in sorted(val_raw_dir.glob("*.tif")):
        struct_name = p.name.split("_")[0]
        raw = tifffile.imread(str(p)).astype(np.float32)  # (9, 502, 502)
        # Directional DC intensity spread
        dc_means = [float(raw[o * 3 : (o + 1) * 3].mean()) for o in range(3)]
        mean_all = float(np.mean(dc_means)) + 1e-8
        dir_spread = (max(dc_means) - min(dc_means)) / mean_all

        # Normalize to [0, 1] per stack for stem coherence check
        r_min, r_max = float(raw.min()), float(raw.max())
        raw_norm = (raw - r_min) / (r_max - r_min + 1e-8)
        _, meta = compute_blind_demod_gated_9ch(raw_norm)
        coh = float(np.mean([m["coherence"] for m in meta]))
        gate = float(np.mean([m["gate"] for m in meta]))

        per_struct[struct_name].append({
            "file": p.name,
            "dir_spread": round(dir_spread, 4),
            "coherence": round(coh, 4),
            "gate": round(gate, 4),
        })

    summary = {}
    for k, rows in per_struct.items():
        if not rows:
            continue
        summary[k] = {
            "n_val": len(rows),
            "mean_dir_spread": round(float(np.mean([r["dir_spread"] for r in rows])), 4),
            "max_dir_spread": round(float(np.max([r["dir_spread"] for r in rows])), 4),
            "mean_coherence": round(float(np.mean([r["coherence"] for r in rows])), 4),
            "mean_gate": round(float(np.mean([r["gate"] for r in rows])), 4),
            "fields": rows,
        }

    out_json = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c27_biosr4_physics_scan.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    counts = build_biosr4()
    print("=== BioSR-4 Dataset Counts ===")
    print(json.dumps(counts, indent=2))
    print(f"Total train={sum(v for k, v in counts.items() if k.startswith('train_'))}, "
          f"val={sum(v for k, v in counts.items() if k.startswith('val_'))}")
    summary = run_physics_scan()
    print("\n=== BioSR-4 Physical Diagnostic Scan (34 val fields) ===")
    for k, v in summary.items():
        print(f"  {k:13s} (n={v['n_val']:2d}): dir_spread={v['mean_dir_spread']:.4f} "
              f"(max {v['max_dir_spread']:.4f}), coherence={v['mean_coherence']:.4f}, gate={v['mean_gate']:.4f}")
