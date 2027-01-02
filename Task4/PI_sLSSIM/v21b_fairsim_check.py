"""B2: fairSIM/test-datasets multi-microscope compatibility pre-check (CPU only)."""

from __future__ import annotations

import csv
import hashlib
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


def http_range_info(url: str, n_bytes: int = 4096) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 ImageRevival-v21b/1.0",
            "Range": f"bytes=0-{n_bytes - 1}",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        status = resp.status
        cr = resp.headers.get("Content-Range", "")
        cl = resp.headers.get("Content-Length", "")
        head = resp.read(n_bytes)
        total = None
        if "/" in cr:
            try:
                total = int(cr.split("/")[-1])
            except ValueError:
                total = None
        elif cl.isdigit():
            total = int(cl)
        return {"status": status, "content_range": cr, "total_bytes": total, "head_hex": head[:16].hex()}


def main() -> None:
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    root_html = http_get(BASE_WEB).decode("utf-8", errors="replace")
    top_blobs = sorted(set(re.findall(r"/fairSIM/test-datasets/blob/master/([^\"'<>/?#]+)", root_html)))
    cs_html = http_get(f"{BASE_WEB}/tree/master/checksums").decode("utf-8", errors="replace")
    cs_blobs = sorted(set(re.findall(r"/fairSIM/test-datasets/blob/master/checksums/([^\"'<>/?#]+)", cs_html)))

    md_docs: dict[str, str] = {}
    for fname in top_blobs:
        if fname.lower().endswith((".md", ".txt")) or "license" in fname.lower():
            md_docs[fname] = http_get(f"{BASE_RAW}/{urllib.request.quote(fname)}").decode("utf-8", errors="replace")

    checksum_docs: dict[str, str] = {}
    for fname in cs_blobs:
        checksum_docs[fname] = http_get(f"{BASE_RAW}/checksums/{urllib.request.quote(fname)}").decode("utf-8", errors="replace")

    manifest = {
        "check_date": "2026-12-29",
        "repo_url": BASE_WEB,
        "top_blobs": top_blobs,
        "checksum_blobs": cs_blobs,
        "md_docs": md_docs,
        "checksum_docs": checksum_docs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"top_blobs": top_blobs, "checksum_blobs": cs_blobs}, indent=2))
    for k, v in md_docs.items():
        if k != "README.md":
            print(f"\n=== {k} ===\n{v[:1500]}")


if __name__ == "__main__":
    main()
