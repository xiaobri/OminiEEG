"""Fit one sleep task using per-window features and its fixed public CBraMod representation."""
import fcntl
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import sleep_rhythm
from methods import sampling
from sleep_rhythm import SleepRhythmFrames, SleepRhythmHead
from train_neural import compact_array


def cached_frames(base, feature, device):
    external = os.environ.get("OMNIEEG_SLEEP_RHYTHM_CACHE")
    directory = Path(external) / base.name if external else base
    directory.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(Path(sleep_rhythm.__file__).read_bytes()).hexdigest()[:16]
    dest = directory / f"rhythm_{signature}.npy"
    with dest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            raw = np.load(base / "x.npy", mmap_mode="r")
            masks = np.load(base / "mask.npy", mmap_mode="r")
            pending = dest.with_suffix(".pending")
            out = None
            with torch.no_grad():
                for start in range(0, len(raw), 24):
                    sl = slice(start, start + 24)
                    values = feature(torch.as_tensor(raw[sl].copy(), device=device),
                                     torch.as_tensor(masks[sl].copy(), device=device)).half().cpu().numpy()
                    if not np.isfinite(values).all():
                        raise ValueError("Nonfinite local sleep features")
                    if out is None:
                        out = np.lib.format.open_memmap(pending, mode="w+", dtype="float16",
                                                        shape=(len(raw), *values.shape[1:]))
                    out[sl] = values
            out.flush()
            del out
            os.replace(pending, dest)
    return np.load(dest, mmap_mode="r")


def fit(base, info, train, out, seed, device, epochs, method):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    feature = SleepRhythmFrames(info).to(device)
    x = torch.from_numpy(cached_frames(base, feature, device)).to(device)
    pub = torch.from_numpy(compact_array(base, info)).to(device)
    labels = np.load(base / "y.npy")
    groups = np.load(base / "groups.npy")
    masks = torch.as_tensor(np.load(base / "mask.npy"), device=device, dtype=torch.bool)
    valid = feature.valid(masks)
    y = torch.as_tensor(labels, device=device)
    head = SleepRhythmHead(x.shape[1], x.shape[2], pub.shape[1], len(info["label_values"]), method).to(device)
    sample = rng.choice(train, min(768, len(train)), replace=False)
    a = x[sample].float()
    mask = valid[sample, :, None, None]
    size = (mask.sum(0, keepdim=True) * a.shape[-1]).clamp_min(1)
    head.mean.copy_((a * mask).sum((0,3), keepdim=True) / size)
    head.scale.copy_((((a-head.mean).square() * mask).sum((0,3), keepdim=True) / size).clamp_min(.035**2).rsqrt())
    q = pub[sample].float()
    head.pm.copy_(q.mean(0))
    head.ps.copy_(q.std(0, unbiased=False).clamp_min(.035).reciprocal())
    del a, q
    weights = sampling(labels, groups, train, .43)
    opt = torch.optim.AdamW(head.parameters(), lr=.00075, weight_decay=.035)
    for ep in range(epochs):
        opt.param_groups[0]["lr"] = .00075 * (.12 + .88 * (1 + math.cos(math.pi * ep / epochs)) / 2)
        rows = rng.choice(train, min(len(train),20480), replace=True, p=weights)
        for ids in np.array_split(rows, math.ceil(len(rows)/128)):
            z, p, m, truth = x[ids], pub[ids], valid[ids], y[ids]
            if rng.random() < .32:
                perm = torch.randperm(len(ids), device=device)
                lam = float(rng.beta(.45, .45))
                scores = head(lam * z + (1-lam) * z[perm], lam * p + (1-lam) * p[perm], m & m[perm])
                loss = lam * F.cross_entropy(scores, truth, label_smoothing=.035)
                loss += (1-lam) * F.cross_entropy(scores, truth[perm], label_smoothing=.035)
            else:
                loss = F.cross_entropy(head(z,p,m), truth, label_smoothing=.035)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.5)
            opt.step()
    out.mkdir(exist_ok=True, parents=True)
    torch.save(dict(kind="sleep_rhythm_" + method, task=info["dataset"], channels=x.shape[1], width=x.shape[2],
                    public_width=pub.shape[1], state=head.cpu().state_dict()), out/"model.pt")
