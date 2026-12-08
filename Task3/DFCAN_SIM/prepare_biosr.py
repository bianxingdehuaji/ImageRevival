# BioSR (.mrc) 数据集归类、16-bit 无损 TIFF 转换与 train/val 科学划分脚本
# 默认采用推荐方案 A：
# - 按独立细胞编号 (Cell_XXX) 85% / 15% 均衡划分 CCPs (54组) 与 Microtubules (55组)，杜绝数据泄漏
# - train: 每个细胞抽取低/中/高 3 档信噪比 (level_02, level_05, level_08)，共 93 x 3 = 279 对
# - val:   每个独立测试细胞抽取中低信噪比 (level_04)，共 16 对 (8 CCPs + 8 Microtubules)

import argparse
from pathlib import Path
import struct
import numpy as np
import tifffile
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SIM_ROOT = PROJECT_ROOT / "datasets" / "Task3"

MRC_MODE_TO_DTYPE = {
    0: np.int8,
    1: np.int16,
    2: np.float32,
    6: np.uint16,
}


def read_mrc(path: Path) -> np.ndarray:
    """零依赖解析标准 MRC2014 二进制文件，返回 [nz, ny, nx] 或 [ny, nx] 原始数组。"""
    raw_bytes = path.read_bytes()
    if len(raw_bytes) < 1024:
        raise ValueError(f"MRC 文件过小，头部不完整: {path}")

    nx, ny, nz, mode = struct.unpack("<4i", raw_bytes[:16])
    nsymbt = struct.unpack("<i", raw_bytes[92:96])[0]
    if mode not in MRC_MODE_TO_DTYPE:
        raise ValueError(f"不支持的 MRC mode={mode}: {path}")

    dtype = np.dtype(MRC_MODE_TO_DTYPE[mode]).newbyteorder("<")
    offset = 1024 + max(0, nsymbt)
    expected_count = nx * ny * nz
    arr = np.frombuffer(raw_bytes, dtype=dtype, count=expected_count, offset=offset)
    if arr.size != expected_count:
        raise ValueError(f"MRC 数据长度不足 ({arr.size} != {expected_count}): {path}")

    arr = arr.reshape((nz, ny, nx))
    return arr[0].copy() if nz == 1 else arr.copy()


def convert_category(
    category_dir: Path,
    train_raw_dir: Path,
    train_gt_dir: Path,
    val_raw_dir: Path,
    val_gt_dir: Path,
    train_levels: list[int],
    val_level: int,
    val_ratio: float,
) -> tuple[int, int, int, int]:
    """按 Cell 编号划分并转换单个 BioSR 类别目录，返回 (train_cells, val_cells, train_pairs, val_pairs)。"""
    cell_dirs = sorted(
        p for p in category_dir.iterdir()
        if p.is_dir() and p.name.startswith("Cell_")
    )
    if not cell_dirs:
        return 0, 0, 0, 0

    n_val = max(1, int(round(len(cell_dirs) * val_ratio)))
    train_cells = cell_dirs[:-n_val]
    val_cells = cell_dirs[-n_val:]
    category_name = category_dir.name

    train_pairs = 0
    for cell_dir in tqdm(train_cells, desc=f"{category_name} -> train", unit="cell"):
        gt_mrc = cell_dir / "SIM_gt.mrc"
        if not gt_mrc.exists():
            continue
        gt_arr = read_mrc(gt_mrc)
        for lv in train_levels:
            raw_mrc = cell_dir / f"RawSIMData_level_{lv:02d}.mrc"
            if not raw_mrc.exists():
                continue
            raw_arr = read_mrc(raw_mrc)
            stem = f"{category_name}_{cell_dir.name}_level_{lv:02d}"
            tifffile.imwrite(train_raw_dir / f"{stem}.tif", raw_arr)
            tifffile.imwrite(train_gt_dir / f"{stem}.tif", gt_arr)
            train_pairs += 1

    val_pairs = 0
    for cell_dir in tqdm(val_cells, desc=f"{category_name} -> val  ", unit="cell"):
        gt_mrc = cell_dir / "SIM_gt.mrc"
        raw_mrc = cell_dir / f"RawSIMData_level_{val_level:02d}.mrc"
        if not gt_mrc.exists() or not raw_mrc.exists():
            continue
        gt_arr = read_mrc(gt_mrc)
        raw_arr = read_mrc(raw_mrc)
        stem = f"{category_name}_{cell_dir.name}_level_{val_level:02d}"
        tifffile.imwrite(val_raw_dir / f"{stem}.tif", raw_arr)
        tifffile.imwrite(val_gt_dir / f"{stem}.tif", gt_arr)
        val_pairs += 1

    return len(train_cells), len(val_cells), train_pairs, val_pairs


def main():
    parser = argparse.ArgumentParser(description="Convert BioSR .mrc datasets into Task3 train/val 16-bit TIFFs")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["CCPs", "Microtubules"],
        help="datasets/Task3/ 下要转换的 BioSR 类别文件夹名",
    )
    parser.add_argument(
        "--train-levels",
        type=int,
        nargs="+",
        default=[2, 5, 8],
        help="训练集抽取的信噪比档位列表 (1~9，默认: 2 5 8)",
    )
    parser.add_argument(
        "--val-level",
        type=int,
        default=4,
        help="验证集抽取的信噪比档位 (1~9，默认: 4)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="按细胞编号划分给验证集的比例 (默认: 0.15)",
    )
    args = parser.parse_args()

    train_raw_dir = SIM_ROOT / "train" / "raw"
    train_gt_dir = SIM_ROOT / "train" / "gt"
    val_raw_dir = SIM_ROOT / "val" / "raw"
    val_gt_dir = SIM_ROOT / "val" / "gt"
    for d in (train_raw_dir, train_gt_dir, val_raw_dir, val_gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    total_train_cells = total_val_cells = 0
    total_train_pairs = total_val_pairs = 0

    for cat in args.categories:
        cat_dir = SIM_ROOT / cat
        if not cat_dir.exists():
            print(f"跳过不存在的类别目录: {cat_dir}")
            continue
        tr_c, va_c, tr_p, va_p = convert_category(
            cat_dir,
            train_raw_dir,
            train_gt_dir,
            val_raw_dir,
            val_gt_dir,
            train_levels=args.train_levels,
            val_level=args.val_level,
            val_ratio=args.val_ratio,
        )
        total_train_cells += tr_c
        total_val_cells += va_c
        total_train_pairs += tr_p
        total_val_pairs += va_p
        print(f"[{cat}] train: {tr_c} cells ({tr_p} pairs) | val: {va_c} cells ({va_p} pairs)")

    print("=" * 60)
    print(f"BioSR 转换完成 (原始 .mrc 已保留):")
    print(f"  训练集: {total_train_cells} 个独立细胞 -> {total_train_pairs} 对 TIFF ({train_raw_dir.parent})")
    print(f"  验证集: {total_val_cells} 个独立细胞 -> {total_val_pairs} 对 TIFF ({val_raw_dir.parent})")


if __name__ == "__main__":
    main()
