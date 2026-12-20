"""C8/C9 controlled phase-loss experiments."""
import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from db.sim_experiment_db import get_sim_connection
from Task4.pupil_fit import XY

PROJECT_ROOT = Path(__file__).resolve().parents[2]
C10 = ("c10block", "c10shuffle")
TERMS = ("c8norm", "c9huber", "c8uniform", "c8shuffle", "c8half", "c8double", "c9cauchy")


def objective(term, r, v, delta, step):
    if term == "c8uniform":
        return r.square().mean()
    if term.startswith("c8") or term in C10:
        w = v.reciprocal()
        if term == "c10block":
            w = w.mean((1, 2, 3, 4), keepdim=True)
        elif term.startswith("c8"):
            w = w / w.mean((1, 2, 3, 4), keepdim=True)
        if term in ("c8shuffle", "c10shuffle"):
            # Same permutation across phases, independent for each patch and direction.
            gen = torch.Generator(device=w.device).manual_seed(19000 + step)
            order = torch.rand(w.flatten(-2).shape, generator=gen, device=w.device).argsort(-1)
            w = w.flatten(-2).gather(-1, order).reshape_as(w)
        return (r.square() * w).mean()
    z = r / v.sqrt()
    if term == "c9huber":
        return 2 * F.huber_loss(z, torch.zeros_like(z), delta=delta)
    if term == "c9cauchy":
        return delta**2 * torch.log1p((z / delta).square()).mean()
    raise ValueError(term)


def grad_norm(loss, model):
    grads = torch.autograd.grad(loss, tuple(p for p in model.parameters() if p.requires_grad),
                                retain_graph=True, allow_unused=True)
    return torch.stack([g.float().norm() for g in grads if g is not None]).norm().item()


@torch.no_grad()
def audit(model, loader, phase, device, ids):
    # Replay first training patches without consuming the matched training RNG stream.
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with get_sim_connection() as conn:
        path = conn.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=84").fetchone()[0]
    ck = torch.load(PROJECT_ROOT / path, map_location="cpu", weights_only=True)
    if ck["phase_calibration_runs"] != ids:
        raise ValueError("Calibration changed since Run 84")
    ref = copy.deepcopy(model).eval()
    ref.load_state_dict(ck["model_state_dict"])
    samples = []
    try:
        for i, (x, _, *meta) in enumerate(loader):
            raw, coord, *rest = [t.to(device) for t in meta]
            r, v = phase(ref(x.to(device)), raw, coord, *rest, components=True)
            dc = raw.reshape(len(x), 3, 3, *raw.shape[-2:]).mean(2, True)[...,11:-11,11:-11]
            samples.append(torch.stack([(r / v.sqrt()).abs(), dc.expand_as(r),
                                        coord[:,4,None,None,None,None].expand_as(r)]).flatten(1).cpu())
            if i == 15:
                break
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
    z, dc, kind = torch.cat(samples, 1).numpy()
    cuts = np.quantile(dc, [1/3, 2/3])
    groups = {"all": z, **{k: z[kind == i] for i,k in enumerate(XY)}}
    groups.update({f"DC{i}": z[np.searchsorted(cuts, dc) == i] for i in range(3)})
    stats = {k: [len(a), *np.round(np.quantile(a, [.5,.9,.95,.99]), 5).tolist()]
             for k,a in groups.items() if len(a)}
    return {"delta": max(0.01, stats["all"][2]), "cuts": cuts.tolist(), "stats": stats, "grad": []}
