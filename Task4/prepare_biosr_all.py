"""Convert BioSR_All ER and F-actin MRC files into 16-bit TIFF pairs for Task4 training.

Matches the existing datasets/Task4/train/{raw,gt} convention:
  - raw: (9, 502, 502) uint16
  - gt:  (1004, 1004) uint16
Skips F-actin_Nonlinear (25-frame 3x NL-SIM, incompatible with 9-frame 2x linear SIM).
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIOSR_ALL_DIR = PROJECT_ROOT / "datasets" / "Task4" / "BioSR_All"
TRAIN_RAW_DIR = PROJECT_ROOT / "datasets" / "Task4" / "train" / "raw"
TRAIN_GT_DIR = PROJECT_ROOT / "datasets" / "Task4" / "train" / "gt"

F_ACTIN_LEVELS = ("level_02", "level_05", "level_08")
ER_LEVELS = ("level_02", "level_04", "level_06")


def read_mrc(path: Path) -> np.ndarray:
    """Read an MRC file (mode 6 uint16 or mode 2 float32) in (z, y, x) order."""
    with path.open("rb") as f:
        header = f.read(1024)
        nx, ny, nz, mode = struct.unpack("<4i", header[:16])
        if mode == 6:
            dtype = np.uint16
        elif mode == 2:
            dtype = np.float32
        else:
            raise ValueError(f"Unsupported MRC mode {mode} in {path}")
        data = np.fromfile(f, dtype=dtype)
    expected = nx * ny * nz
    if data.size != expected:
        raise ValueError(f"Size mismatch in {path}: got {data.size}, expected {expected}")
    return data.reshape((nz, ny, nx))


def save_pair(raw_path: Path, gt_path: Path, stem: str) -> None:
    raw = read_mrc(raw_path)
    gt = read_mrc(gt_path)
    if gt.shape == (1, gt.shape[1], gt.shape[2]):
        gt = gt[0]
    if raw.ndim != 3 or raw.shape[0] != 9 or gt.ndim != 2:
        raise ValueError(f"Unexpected shapes raw={raw.shape}, gt={gt.shape} for {stem}")
    _, h, w = raw.shape
    if gt.shape != (2 * h, 2 * w):
        raise ValueError(f"Scale mismatch raw={raw.shape}, gt={gt.shape} for {stem}")
    if h != 502 or w != 502:
        if h < 502 or w < 502:
            raise ValueError(f"Image too small raw={raw.shape} for {stem}")
        y0 = (h - 502) // 2
        x0 = (w - 502) // 2
        raw = raw[:, y0 : y0 + 502, x0 : x0 + 502]
        gt = gt[2 * y0 : 2 * y0 + 1004, 2 * x0 : 2 * x0 + 1004]
        print(f"[CROP] {stem}: ({h}, {w}) -> (502, 502) at offset ({y0}, {x0})")

    out_raw = TRAIN_RAW_DIR / f"{stem}.tif"
    out_gt = TRAIN_GT_DIR / f"{stem}.tif"
    tifffile.imwrite(out_raw, raw)
    tifffile.imwrite(out_gt, gt)


def ingest_f_actin() -> tuple[int, int]:
    src_dir = BIOSR_ALL_DIR / "F-actin"
    converted = 0
    skipped = 0
    if not src_dir.is_dir():
        print(f"[WARN] Missing {src_dir}")
        return 0, 0

    for cell_dir in sorted(p for p in src_dir.iterdir() if p.is_dir()):
        gt_path = cell_dir / "SIM_gt.mrc"
        if not gt_path.is_file():
            skipped += 1
            continue
        for level in F_ACTIN_LEVELS:
            raw_path = cell_dir / f"RawSIMData_{level}.mrc"
            if not raw_path.is_file():
                skipped += 1
                continue
            stem = f"F-actin_{cell_dir.name}_{level}"
            save_pair(raw_path, gt_path, stem)
            converted += 1
    return converted, skipped


def ingest_er() -> tuple[int, int]:
    src_dir = BIOSR_ALL_DIR / "ER"
    converted = 0
    skipped = 0
    if not src_dir.is_dir():
        print(f"[WARN] Missing {src_dir}")
        return 0, 0

    for cell_dir in sorted(p for p in src_dir.iterdir() if p.is_dir()):
        raw_dir = cell_dir / "RawSIMData"
        gt_dir = cell_dir / "GTSIM"
        if not (raw_dir.is_dir() and gt_dir.is_dir()):
            skipped += 1
            continue
        for level in ER_LEVELS:
            raw_path = raw_dir / f"RawSIMData_{level}.mrc"
            gt_path = gt_dir / f"GTSIM_{level}.mrc"
            if not (raw_path.is_file() and gt_path.is_file()):
                skipped += 1
                continue
            stem = f"ER_{cell_dir.name}_{level}"
            save_pair(raw_path, gt_path, stem)
            converted += 1
    return converted, skipped


def main() -> None:
    TRAIN_RAW_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_GT_DIR.mkdir(parents=True, exist_ok=True)

    fa_ok, fa_skip = ingest_f_actin()
    print(f"F-actin: converted={fa_ok}, skipped={fa_skip}")

    er_ok, er_skip = ingest_er()
    print(f"ER:      converted={er_ok}, skipped={er_skip}")

    total_raw = len(list(TRAIN_RAW_DIR.glob("*.tif")))
    total_gt = len(list(TRAIN_GT_DIR.glob("*.tif")))
    print(f"Total train TIFFs -> raw={total_raw}, gt={total_gt}")


if __name__ == "__main__":
    main()
