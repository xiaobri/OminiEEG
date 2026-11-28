"""Initialize a single CBraMod montage using source-only, class-discriminative spatial filters."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F


@torch.no_grad()
def initialize_montage(net, info, raw, masks, labels, groups, train, seed, method):
    rng = np.random.default_rng(seed)
    device = net.offset.device
    channels, length = info['input_shapes'][0]
    classes = len(info['label_values'])
    hz = torch.fft.rfftfreq(length, 1 / info['sampling_rate_hz']).to(device)
    bank = torch.stack([torch.sigmoid((hz - lo) * 2) * torch.sigmoid((hi - hz) * 2)
                        for lo, hi in ((3, 8), (8, 14), (14, 27), (27, 44))])
    cov = torch.zeros(classes, len(bank), channels, channels, dtype=torch.float64, device=device)
    counts = np.zeros(classes, dtype=np.int64)
    for person in np.unique(groups[train]):
        rows = train[groups[train] == person]
        for label in np.unique(labels[rows]):
            subset = rows[labels[rows] == label]
            ids = rng.choice(subset, min(24, len(subset)), replace=False)
            x = torch.as_tensor(raw[ids], device=device).float()
            x = (x - x.mean(-1, keepdim=True)) * torch.as_tensor(masks[ids], device=device)[:, :, None]
            signals = torch.fft.irfft(torch.fft.rfft(x)[:, None] * bank[:, None, :], n=length)
            scatter = signals @ signals.mT
            scale = scatter.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(.001)
            cov[label] += (scatter / scale[..., None, None]).double().mean(0)
            counts[label] += 1
    if not counts.all():
        raise ValueError('Every montage class needs source training samples')
    cov /= torch.as_tensor(counts, device=device)[:, None, None, None]
    pooled = cov.mean(0)
    eye = torch.eye(channels, device=device, dtype=cov.dtype)
    eig, vec = torch.linalg.eigh(.75 * pooled + .25 * eye)
    white = (vec * eig.clamp_min(.01).rsqrt()[:, None, :]) @ vec.mT
    eig, vec = torch.linalg.eigh(white @ (cov - pooled) @ white)
    filters = F.normalize((white @ vec).mT, dim=-1).flatten(0, 2).cpu().numpy()
    strengths = eig.abs().flatten().cpu().numpy()
    selected = []
    for idx in np.argsort(-strengths):
        row = filters[idx]
        if selected and np.max(np.abs(np.asarray(selected) @ row)) > .87:
            continue
        selected.append(row)
        if len(selected) == net.size:
            break
    if not selected:
        return
    vectors = np.asarray(selected)
    initial = net.initial.cpu().numpy()
    similarity = vectors @ initial.T
    candidates, sensors = linear_sum_assignment(-np.abs(similarity))
    oriented = vectors[candidates] * np.where(similarity[candidates, sensors] >= 0, 1., -1.)[:, None]
    strength = .27 if 'mild' in method else .53
    net.offset[sensors] = strength * (torch.as_tensor(oriented, device=device, dtype=net.offset.dtype) - net.initial[sensors])
