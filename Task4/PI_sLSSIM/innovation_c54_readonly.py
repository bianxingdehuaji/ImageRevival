"""Exploratory C54 score changes. Reads JSON only, no model imports."""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FIELDS = ROOT / "output/Task4/PI_sLSSIM/archive_records/c54_response/fields"
RUNS = {"Two": [138, 141, 142], "Aniso": [173, 195, 197], "C50": [219, 221, 220]}


def load_scores(photons, modulation):
    batches = []
    grid = None
    for i in range(18):
        path = FIELDS / f"{i:02}_{photons}_{modulation}.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert (doc["j"], doc["photons"], doc["mod"], doc["runs"]) == (
            i, photons, modulation / 10, RUNS
        )
        rows = doc["rows"]
        keys = [(row["kind"], row["value"]) for row in rows]
        if grid is None:
            grid = keys
        assert keys == grid and len(set(keys)) == 25 and keys[0] == ("base", 0)
        batches.append([[[e["cosine"] for e in row["scores"][model]]
                         for model in RUNS] for row in rows])
    scores = np.asarray(batches)
    assert scores.shape == (18, 25, 3, 3) and np.isfinite(scores).all()
    return grid, scores


if __name__ == "__main__":
    print("photons,mod,kind,size,model,base,end,mean_abs_change,smallest_change,also_lowest_end")
    for photons in (900, 300):
        for modulation in (8, 4):
            grid, scores = load_scores(photons, modulation)
            for kind, size in grid:
                if size <= 0:
                    continue
                pert = scores[:, [grid.index((kind, sign * size)) for sign in (-1, 1)]]
                base = scores[:, 0].mean(2)
                end = pert.mean((1, 3))
                change = np.abs(pert - scores[:, :1]).mean((1, 3))
                for j, model in enumerate(RUNS):
                    low = change[:, j] < np.delete(change, j, axis=1).min(1)
                    worst = end[:, j] < np.delete(end, j, axis=1).min(1)
                    print(photons, modulation / 10, kind, size, model, base[:, j].mean(),
                          end[:, j].mean(), change[:, j].mean(), low.sum(),
                          (low & worst).sum(), sep=",")
