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
    from sleep_objective import SleepObjective
    objective = SleepObjective(labels, groups, train, device)
    weights = objective.sampling(sampling(labels, groups, train, .43))
    style = None
    if objective.settings.get("stage_mix"):
        masks_cpu = np.load(base / "mask.npy", mmap_mode="r")
        style = FoldStageMix(objective.settings, groups, masks_cpu, train, device)
    opt = torch.optim.AdamW(head.parameters(), lr=.00075, weight_decay=.035)
    for ep in range(epochs):
        opt.param_groups[0]["lr"] = .00075 * (.12 + .88 * (1 + math.cos(math.pi * ep / epochs)) / 2)
        rows = rng.choice(train, min(len(train),20480), replace=True, p=weights)
        for ids in np.array_split(rows, math.ceil(len(rows)/128)):
            z, p, m, truth = x[ids], pub[ids], valid[ids], y[ids]
            if style is not None:
                z, p = style.apply(z, p, truth, ids)
            if rng.random() < .32:
                perm = torch.randperm(len(ids), device=device)
                lam = float(rng.beta(.45, .45))
                scores = head(lam * z + (1-lam) * z[perm], lam * p + (1-lam) * p[perm], m & m[perm])
                loss = lam * objective.loss(scores, truth, label_smoothing=.035)
                loss += (1-lam) * objective.loss(scores, truth[perm], label_smoothing=.035)
            else:
                loss = objective.loss(head(z,p,m), truth, label_smoothing=.035)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.5)
            opt.step()
    out.mkdir(exist_ok=True, parents=True)
    torch.save(dict(kind="sleep_rhythm_" + method, task=info["dataset"], channels=x.shape[1], width=x.shape[2],
                    public_width=pub.shape[1], state=head.cpu().state_dict()), out/"model.pt")


class FoldStageMix:
    """Augment a training epoch using a same-stage, different-subject donor."""
    def __init__(self, settings, groups, masks, train, device):
        self.mode = settings["stage_mix"]
        self.strength = settings["strength"]
        self.probability = settings["probability"]
        # Only source-training subject and mask identities enter the lookup tables.
        self.groups = torch.full((len(groups),), -1, dtype=torch.long, device=device)
        self.montages = torch.full_like(self.groups, -1)
        _, people = np.unique(groups[train], return_inverse=True)
        _, montages = np.unique(np.asarray(masks[train]).reshape(len(train), -1), axis=0, return_inverse=True)
        self.groups[train] = torch.as_tensor(people, device=device)
        self.montages[train] = torch.as_tensor(montages, device=device)

    def apply(self, features, public, labels, rows):
        subjects = self.groups[rows]
        montages = self.montages[rows]
        valid = (labels[:, None] == labels) & (subjects[:, None] != subjects)
        valid &= (montages[:, None] == montages)
        priority = torch.rand(valid.shape, device=features.device).masked_fill(~valid, -1.)
        best, partner = priority.max(1)
        use = (best >= 0) & (torch.rand(len(rows), device=features.device) < self.probability)
        rate = self.strength * use.float()
        if self.mode == "interpolate":
            shape = (len(rows),) + (1,) * (features.ndim - 1)
            mixed = torch.lerp(features.float(), features[partner].float(), rate.reshape(shape))
        elif self.mode == "temporal_patch":
            frames = features.shape[-1]
            length = min(frames, max(1, round(self.strength * frames)))
            start = torch.randint(frames - length + 1, (len(rows), 1), device=features.device)
            positions = torch.arange(frames, device=features.device)
            mask = use[:, None] & (positions >= start) & (positions < start + length)
            shape = (len(rows),) + (1,) * (features.ndim - 2) + (frames,)
            mixed = torch.where(mask.reshape(shape), features[partner], features)
            rate = (length / frames) * use.float()
        else:
            raise ValueError("Unknown stage-preserving augmentation")
        summary = torch.lerp(public.float(), public[partner].float(), rate[:, None])
        return mixed.to(features.dtype), summary.to(public.dtype)
