"""OE follow-up experiments. Keep all C32 artifacts immutable."""
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from Task4.PI_sLSSIM import run_c32_suite as c
from db import sim_experiment_db as db

ARCH = PROJECT_ROOT / "output/Task4/PI_sLSSIM/archive_records/c33"
CACHE = ARCH.parents[1] / "_c33_oe_cache"
PROTOCOL = PROJECT_ROOT / "log/2026-12-26_Task4_C33_OE_protocol.md"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def source(rid):
    with sqlite3.connect(db.SIM_DB_PATH.as_uri() + "?mode=ro", uri=True) as con:
        name, rel = con.execute("SELECT model_name,ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()
    return name, PROJECT_ROOT / rel


def status(stage, **kw):
    save(ARCH / (stage + "_status.json"), dict(updated=time.strftime("%Y-%m-%d %H:%M:%S"), **kw))
    print(stage, kw, flush=True)


def prepare():
    import shutil
    import numpy as np
    import tifffile
    raws = sorted((c.BIOSR4_ROOT / "train/raw").glob("*.tif"))
    assert len(raws) == 582
    c.CACHE_ROOT = CACHE
    folder = CACHE / "multi_wiener"
    sizes = {}
    for p in raws:
        with tifffile.TiffFile(p.parent.parent / "gt" / p.name) as gt:
            sizes[folder / (p.stem + ".npy")] = (9, *gt.pages[0].shape)
    if "--verify" in sys.argv:
        # A running producer can keep writing its own cache without interruption.
        while True:
            todo = [f for f, shape in sizes.items() if not f.exists() or
                    f.stat().st_size < 128 + 2 * int(np.prod(shape))]
            if not todo:
                time.sleep(5)
                break
            status("cache", state="validating progress", remaining=len(todo))
            time.sleep(30)
    missing = sum(not (folder / (p.stem + ".npy")).exists() for p in raws)
    required = sum(int(np.prod(shape))*2 + 128 for f,shape in sizes.items() if not f.exists())
    while required and shutil.disk_usage(PROJECT_ROOT).free < required + 2500000000:
        status("cache", state="waiting for disk", remaining=missing)
        time.sleep(60)
    if missing:
        status("cache", state="building", remaining=missing)
        c.build_cache("multi_wiener", raws)
    for file,shape in sizes.items():
        x = np.load(file, mmap_mode="r")
        if x.shape != shape or x.dtype != np.float16 or not np.isfinite(x).all():
            raise ValueError(f"Invalid C33 feature cache: {file}")
    status("cache", state="ready", fields=len(raws), sizes=sorted(set(sizes.values())))


if __name__ == "__main__":
    prepare()
