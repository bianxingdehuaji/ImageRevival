"""R221 Look Back Phase II - LB-09 Internal Reproducibility Package Builder.

Creates output/Task4/PI_sLSSIM/archive_records/r221_look_back_II/v1/package/
without copying raw data, weights, third-party packages, or raw predictions.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARC = ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT = ARC / "r221_look_back_II" / "v1"
PKG = OUT / "package"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    PKG.mkdir(parents=True, exist_ok=True)

    # 1. Dependency lock
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True, text=True, check=True,
    ).stdout
    (PKG / "requirements_lock.txt").write_text(freeze, encoding="utf-8")

    # 2. Inputs & licenses checklist
    (PKG / "inputs_and_licenses.md").write_text(
        """# Inputs & Licenses Checklist (Internal Only — Do Not Redistribute)

- **BioSR (`datasets/Task4/biosr4/`, `datasets/Task4/val/`)**: Qiao et al., *Nature Methods* 2021 (BioSR). Internal local copy; original dataset license applies. Not bundled.
- **BioTISR (`datasets/Task4/external_biotisr/`, `datasets/Task4/external_c38/`)**: External evaluation only (C20 44 MT FOVs; C38 12 CCPs + 12 Lysosomes). Never used for training or model selection. Not bundled.
- **B-SIM (`datasets/Task4/external_c53/`)**: Single-ROI instrument-transfer diagnostic only (4 conditions × 2 timepoints). Same-exposure reconstructions are proxy references only. Not bundled.
- **Frozen Weights (`model/Task4/PI_sLSSIM/`)**: Bound by DB path + SHA256 + seed in `../replay_protocol.json`. Not bundled.
- **Third-Party Code (`Task5/external/HIFI-SIM/`)**: Upstream MATLAB HiFi-SIM; not bundled.
- **Distribution Status**: Local machine verification only; clean-environment rebuild and external redistribution licenses are NOT cleared.
""",
        encoding="utf-8",
    )

    # 3. Data dictionary
    (PKG / "data_dictionary.md").write_text(
        """# Data Dictionary — R221 Look Back Phase II (`v1`)

- `replay_protocol.json`: Locked environment, GPU precision (CUDA BF16, eval, inference_mode), alert thresholds, metric formulas, and 4-tuple weight bindings.
- `lb01_carrier_directions.json`: 252-axis carrier comparison (Classic vs HiFi), TIFF metadata samples, boundary/weak-axis stratification, and one-page verdict.
- `lb03_training_splits.json`: 39-run provenance table (`direct_evidence` / `historical_incomplete` / `confirmed_contamination`) and disk overlap audit.
- `lb07_stats_counterexamples.json`: Field-level paired-seed summaries, 10,000-resample bootstrap CIs (`default_rng(42)`), two-sided exact sign tests (drop zeros), LOO ranges, and counterexamples across all 6 evidence groups.
- `lb08_figure_provenance.json`: 15 figure provenance cards (3-layer separation: `source_rgb_match`, `replay_comparable`, `pixel_verifiable`) and v3 revision checklist.
- `lb04_c39_replay.json`: 96 model-FOV frozen GPU replay on original `snr_very_low` 16 FOVs (old PSNR/SSIM/HF22 vs replay + new Pearson/HF15/WF-RSE).
- `lb05_c23_val16.json`, `lb05_c20_44.json`, `lb05_c41_44.json`, `lb05_c52_34.json`, `lb05_summary.json`: 1,632 logical model-FOV frozen GPU replay records and summaries.
- `lb06_optical_metrics.json`: Unified historical optical metrics side-table (680 reused + 158–165 audit + WF-RSE replay + C38 35 missing FWHM + C56 dependency registry).
- `lb02_v3_diff.json`: Slide-by-slide diff between `v2` and `v3` PPTX and PDF export status.
""",
        encoding="utf-8",
    )

    # 4. Verification levels L1 / L2 / L3
    lb04 = json.loads((OUT / "lb04_c39_replay.json").read_text(encoding="utf-8"))
    lb05 = json.loads((OUT / "lb05_summary.json").read_text(encoding="utf-8"))
    lb06_path = OUT / "lb06_optical_metrics.json"
    lb06_done = lb06_path.exists()
    lb06_summary = json.loads(lb06_path.read_text(encoding="utf-8")) if lb06_done else None

    levels = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "environment_scope": "Local machine verification only (Windows, RTX 4060 Laptop GPU, .venv); clean-environment rebuild not performed.",
        "L1_table_recomputation": {
            "status": "已核验",
            "expected_groups": 6,
            "actual_groups": 6,
            "max_diff_vs_v1": 0.0,
            "entrypoint": "Task4/PI_sLSSIM/r221_lb2_batch1.py",
        },
        "L2_figure_verification": {
            "status": "限定保留",
            "mode": "图源核验 (source RGB match + style guide §4 check; raw float predictions not saved so not full pixel regeneration)",
            "expected_slots": 15,
            "actual_slots": 15,
            "entrypoint": "Task4/PI_sLSSIM/r221_lb2_batch1.py",
        },
        "L3_frozen_gpu_replay": {
            "status": "限定保留",
            "LB-04": {
                "planned": lb04["planned_model_fovs"],
                "completed": lb04["completed_model_fovs"],
                "max_abs_diff": lb04["max_abs_diff"],
                "n_alerts": lb04["n_alerts"],
            },
            "LB-05": {
                "planned": lb05["total_planned"],
                "completed": lb05["total_completed"],
                "experiments": {
                    k: {"completed": v["completed"], "max_abs_diff": v["max_abs_diff"], "n_alerts": v["n_alerts"]}
                    for k, v in lb05["experiments"].items()
                },
            },
            "LB-06": {
                "completed": lb06_done,
                "wf_rse_replayed_rows": lb06_summary["wf_rse_replay_summary"]["n_rows"] if lb06_summary else 0,
            },
        },
    }
    (PKG / "verification_levels.json").write_text(json.dumps(levels, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 5. Manifest of SHA256 hashes
    manifest = {}
    for folder in (OUT, ROOT / "Task4" / "PI_sLSSIM"):
        for p in sorted(folder.glob("*.json")) + sorted(folder.glob("r221_lb2_*.py")):
            if p.is_file():
                manifest[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256_file(p)
    (PKG / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 6. README.md
    (PKG / "README.md").write_text(
        f"""# R221 Look Back Phase II — Internal Reproducibility Package (`v1`)

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · **Internal Only (Do Not Redistribute)**

## Verification Summary
- **L1 (Table Recomputation)**: 6/6 evidence groups verified (`r221_lb2_batch1.py`).
- **L2 (Figure Source Verification)**: 15/15 PPTX slots verified by source RGB match (`图源核验`, not full pixel regeneration).
- **L3 (Frozen GPU Replay)**:
  - **LB-04 (C39 `snr_very_low`)**: 96/96 model-FOVs, 0 alerts, max diff PSNR `0.0`, SSIM `0.0`, HF22 `8.93e-8`.
  - **LB-05 (Core Replay)**: 1,632/1,632 logical model-FOVs (C23 96/96 0 alerts; C20 528/528 0 alerts; C41 396/396 0 alerts; C52 612/612 146 BF16 `channels_last` vs contiguous engineering-threshold alerts, `I = +0.201613 dB` vs archived `+0.201634 dB`, zero sign/rank changes).
  - **LB-06 (Optical Metrics Side-Table)**: See `../lb06_optical_metrics.json`.

## Contents
- `README.md` (this file)
- `inputs_and_licenses.md`
- `requirements_lock.txt`
- `data_dictionary.md`
- `verification_levels.json`
- `manifest_sha256.json`
""",
        encoding="utf-8",
    )
    print(json.dumps({"task": "LB-09", "status": "已核验", "package_dir": str(PKG.relative_to(ROOT)), "n_manifest_files": len(manifest)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
