"""Read-only paired contrasts for C20, using existing C36 records. No inference."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARCH = ROOT / "output/Task4/PI_sLSSIM/archive_records"


def read(name):
    return json.loads((ARCH / name).read_text(encoding="utf8"))


def main():
    ids = [x["cell"] for x in read("c34_review/external.json")["manifest"] if x["c20"]]
    assert len(ids) == len(set(ids)) == 44
    pairs = []
    for i in ids:
        name = f"Microtubules_Cell_{i:03}_level_02.tif"
        records = [read(f"c36/{src}/{name}.json") for src in ("reverse", "hifi_transfer")]
        assert all(row["file"] == name for row in records)
        pairs.append([[row["aniso"], row["two"]] for row in records])
    # Field, carrier source, method, seed, band.
    values = np.asarray(pairs, float)
    assert values.shape == (44, 2, 2, 3, 2) and np.isfinite(values).all()
    idx = np.random.default_rng(42).integers(0, 44, (10000, 44))
    for band, label in enumerate(["HF15", "HF22"]):
        gap = values[:, :, 0, :, band] - values[:, :, 1, :, band]
        a, b = gap.mean(axis=2).T
        contrasts = np.column_stack((a, b, b-a))
        print(label, "Aniso minus Two: classic, HiFi-derived, change")
        print("Means", contrasts.mean(0))
        print("95% field CI", np.quantile(contrasts[idx].mean(1), [.025, .975], axis=0))
        print("Seed means by carrier", gap.mean(0))
        print("Positive fields", (contrasts > 0).sum(0))
        print("Positive to negative", ((a > 0) & (b < 0)).sum())
        print("Negative to positive", ((a < 0) & (b > 0)).sum())
        print("Leave-one-field-out range", np.quantile(((b-a).sum()-(b-a))/43, [0, 1]))


if __name__ == "__main__":
    main()
