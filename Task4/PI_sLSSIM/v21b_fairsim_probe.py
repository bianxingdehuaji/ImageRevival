"""B2 Step 2: Inspect fairSIM parameter files and verify TIFF frame count / dimensions via HTTP Range."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "datasets" / "Task4" / "external_v21b" / "fairsim"
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records" / "v2_1_phase2_builder_b" / "fairsim"

BASE_RAW = "https://raw.githubusercontent.com/fairSIM/test-datasets/master"
BASE_WEB = "https://github.com/fairSIM/test-datasets"


def http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ImageRevival-v21b/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_head_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0 ImageRevival-v21b/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        cl = resp.headers.get("Content-Length", "")
        return int(cl) if cl.isdigit() else None


def main() -> None:
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fetch parameters/ listing and contents
    p_html = http_get(f"{BASE_WEB}/tree/master/parameters").decode("utf-8", errors="replace")
    p_blobs = sorted(set(re.findall(r"/fairSIM/test-datasets/blob/master/parameters/([^\"'<>/?#]+)", p_html)))
    param_texts = {}
    for pb in p_blobs:
        try:
            param_texts[pb] = http_get(f"{BASE_RAW}/parameters/{urllib.request.quote(pb)}").decode("utf-8", errors="replace")
        except Exception as exc:
            param_texts[pb] = f"ERR: {exc}"

    # 2. Check representative candidate URLs (HEAD size first; download ONLY if <= 15 MB to inspect full TIFF tags/pages)
    candidates = [
        ("OMXv4-Bielefeld", "OMX_U2OS_Tubulin_525nm.tif", "https://github.com/fairSIM/test-datasets/releases/download/OMXv4-Bielefeld/OMX_U2OS_Tubulin_525nm.tif"),
        ("OMXv4-Bielefeld", "OMX_Tetraspeck200_680nm.tif", "https://github.com/fairSIM/test-datasets/releases/download/OMXv4-Bielefeld/OMX_Tetraspeck200_680nm.tif"),
        ("ZeissElyraS1-Wuerzburg", "Zeiss_Actin_525nm_crop.tif", "https://github.com/fairSIM/test-datasets/releases/download/ZeissElyraS1-Wuerzburg/Zeiss_Actin_525nm_crop.tif"),
        ("SLM-SIM-Bielefeld", "SLM-SIM_Tetraspeck200_680nm.tif", "https://github.com/fairSIM/test-datasets/releases/download/SLM-SIM-Bielefeld/SLM-SIM_Tetraspeck200_680nm.tif"),
        ("TIRF-SIM-Georgia", "TIRF_Tubulin_525nm.tif", "https://github.com/fairSIM/test-datasets/releases/download/TIRF-SIM-Georgia/TIRF_Tubulin_525nm.tif"),
    ]

    # Parse expected SHA256s from source_manifest.json
    prev = json.loads((OUT_DIR / "source_manifest.json").read_text(encoding="utf-8"))
    expected_sha: dict[str, str] = {}
    for k, txt in prev.get("checksum_docs", {}).items():
        if k.endswith(".sha256"):
            for line in txt.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2:
                    expected_sha[Path(parts[-1]).name] = parts[0].lower()

    rows = []
    total_dl = 0
    for dev, fname, url in candidates:
        size = None
        try:
            size = http_head_size(url)
        except Exception as exc:
            size = None
        row: dict[str, Any] = {
            "device": dev,
            "filename": fname,
            "url": url,
            "remote_bytes": size,
            "expected_sha256": expected_sha.get(fname, "UNKNOWN"),
            "downloaded": False,
            "actual_sha256": "",
            "sha_match": "",
            "n_pages": "",
            "shape": "",
            "dtype": "",
            "is_3x3_9frame_2d": "",
            "notes": "",
        }
        # Only download small representative files (<= 15 MB) for OMX/Zeiss/SLM (skip Georgia historical fail)
        if dev != "TIRF-SIM-Georgia" and size is not None and size <= 15 * 1024 * 1024 and total_dl + size <= 40 * 1024 * 1024:
            dest = DATA_DIR / dev / fname
            if dest.exists() and dest.stat().st_size == size:
                raw_bytes = dest.read_bytes()
            else:
                raw_bytes = http_get(url, timeout=60)
                total_dl += len(raw_bytes)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw_bytes)
            act_sha = hashlib.sha256(raw_bytes).hexdigest()
            row["downloaded"] = True
            row["actual_sha256"] = act_sha
            row["sha_match"] = (act_sha == row["expected_sha256"]) if row["expected_sha256"] != "UNKNOWN" else "NO_REF_SHA"
            with tifffile.TiffFile(io.BytesIO(raw_bytes)) as tf:
                row["n_pages"] = len(tf.pages)
                s0 = tf.series[0]
                row["shape"] = str(list(s0.shape))
                row["dtype"] = str(s0.dtype)
                # Check if 9 frames (3x3 2D-SIM) vs 15 frames (3x5 3D-SIM)
                n_frames = int(np.prod(s0.shape[:-2])) if len(s0.shape) >= 3 else 1
                row["is_3x3_9frame_2d"] = (n_frames == 9)
                if n_frames == 15:
                    row["notes"] = "15 frames (3 angles x 5 phases = 3D-SIM, incompatible with 9-frame 2D-SIM models)"
                elif n_frames == 9:
                    row["notes"] = "9 frames (3 angles x 3 phases = 2D-SIM candidate)"
                else:
                    row["notes"] = f"{n_frames} frames total (multi-z or multi-t stack)"
        elif dev == "TIRF-SIM-Georgia":
            row["notes"] = "Historical pre-check FAILED (frame-order inconsistency in C53 log); not re-downloaded"
        rows.append(row)

    prev["parameter_files"] = p_blobs
    prev["parameter_texts"] = {k: v[:2000] for k, v in param_texts.items()}
    prev["total_tiff_bytes_downloaded"] = total_dl
    prev["candidate_checks"] = rows
    (OUT_DIR / "source_manifest.json").write_text(json.dumps(prev, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (OUT_DIR / "compatibility.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(json.dumps({"param_files": p_blobs, "total_dl_mb": round(total_dl / 1e6, 2), "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
