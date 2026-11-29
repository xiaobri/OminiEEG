"""Fit frequency and temporal variability features jointly with a single public encoder readout."""
import fcntl
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import band_contrast
from band_contrast import BandClassifier, BandContrast
from methods import sampling
from train_neural import compact_array


def descriptors(base, info, device):
    signature = hashlib.sha256(Path(band_contrast.__file__).read_bytes()).hexdigest()[:16]
    final = base / f"band_contrast_{signature}.npy"
    with final.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not final.exists():
            feature = BandContrast(info).to(device).eval()
            raw = np.load(base / "x.npy", mmap_mode="r")
            masks = np.load(base / "mask.npy", mmap_mode="r")
            tmp = final.with_suffix(".pending")
            dest = None
            with torch.inference_mode():
                for start in range(0, len(raw), 32):
                    part = slice(start, start + 32)
                    values = feature(torch.as_tensor(raw[part].copy(), device=device), torch.as_tensor(masks[part].copy(), device=device)).half().cpu().numpy()
                    if not np.isfinite(values).all():
                        raise ValueError("Invalid single-window band descriptor")
                    if dest is None:
                        dest = np.lib.format.open_memmap(tmp, mode="w+", dtype="float16", shape=(len(raw), values.shape[1]))
                    dest[part] = values
            dest.flush()
            del dest
            os.replace(tmp, final)
    return np.load(final, mmap_mode="r")


def fit(base, info, train, out, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = descriptors(base, info, device)
    public = compact_array(base, info)
    y = np.load(base / "y.npy")
    groups = np.load(base / "groups.npy")
    weights = sampling(y, groups, train, .7)
    h = BandClassifier(x.shape[1], public.shape[1], len(info["label_values"])).to(device)
    sample = rng.choice(train, min(4096, len(train)), replace=False)
    for matrix, center, scale in ((x, h.center, h.scale), (public, h.public_center, h.public_scale)):
        v = torch.as_tensor(matrix[sample], device=device).float()
        center.copy_(v.mean(0))
        scale.copy_(v.std(0, unbiased=False).clamp_min(.045).reciprocal())
    opt = torch.optim.AdamW(h.parameters(), lr=.0007, weight_decay=.04)
    for epoch in range(24):
        opt.param_groups[0]["lr"] = .0007 * (.14 + .86 * (1 + math.cos(math.pi * epoch / 24)) / 2)
        order = rng.choice(train, min(len(train), 14000), replace=True, p=weights)
        for ix in np.array_split(order, (len(order) + 127) // 128):
            a, p = [torch.as_tensor(matrix[ix], device=device).float() for matrix in (x, public)]
            truth = torch.as_tensor(y[ix], device=device)
            if rng.random() < .45:
                perm = torch.randperm(len(ix), device=device)
                lam = float(rng.beta(.4, .4))
                z = h(lam * a + (1-lam) * a[perm], lam * p + (1-lam) * p[perm])
                loss = lam * F.cross_entropy(z, truth, label_smoothing=.04) + (1-lam) * F.cross_entropy(z, truth[perm], label_smoothing=.04)
            else:
                loss = F.cross_entropy(h(a, p), truth, label_smoothing=.04)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(), 1.5)
            opt.step()
    out.mkdir(exist_ok=True, parents=True)
    torch.save(dict(kind="band_contrast", task=info["dataset"], width=x.shape[1], public_width=public.shape[1], state=h.cpu().state_dict()), out / "model.pt")
