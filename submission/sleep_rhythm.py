"""Local waveform morphology and frequency ridges from a single 30-second epoch."""
import re

import torch
from torch import nn
from torch.nn import functional as F


class SleepRhythmFrames(nn.Module):
    def __init__(self, info):
        super().__init__()
        self.rate = int(info["sampling_rate_hz"])
        self.width = 2 * self.rate
        self.step = self.rate // 2
        self.register_buffer("window", torch.hann_window(self.width))
        hz = torch.fft.rfftfreq(self.width, 1 / self.rate)
        centers = torch.tensor([.5, 1., 1.5, 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.,
                                13., 14., 15., 16., 17.5, 20., 24., 29., 35., 44.])
        bandwidth = (.12 * centers).clamp(.55, 2.8)
        bank = torch.exp(-.5 * ((hz[:, None] - centers[None, :]) / bandwidth[None, :]).square())
        self.register_buffer("bank", bank / bank.sum(0))
        self.register_buffer("sigma_freq", centers[12:19])
        self.register_buffer("low_filter", torch.sigmoid((hz - .4) * 8) * torch.sigmoid((5.0 - hz) * 4))
        regions = {}
        pairs = []
        for i, name in enumerate(info["channel_names"]):
            match = re.fullmatch(r"([FCO])(\d+)-([AM]\d+)", name.upper().removeprefix("EEG ").strip())
            if match:
                region, side, ref = match.groups()
                regions[(region, int(side) % 2, ref)] = i
        for (region, side, ref), source in regions.items():
            other = regions.get(({"F":"C", "C":"O"}.get(region), side, ref))
            if other is not None:
                pairs.append((source, other))
        self.register_buffer("first", torch.tensor([a for a,_ in pairs], dtype=torch.long))
        self.register_buffer("second", torch.tensor([b for _,b in pairs], dtype=torch.long))

    def valid(self, mask):
        return torch.cat((mask, mask[:, self.first] & mask[:, self.second]), dim=1)

    def forward(self, x, mask):
        valid = self.valid(mask)
        signal = torch.cat((x, x[:, self.first] - x[:, self.second]), dim=1)
        signal = torch.nan_to_num(signal.float(), nan=0., posinf=0., neginf=0.).clamp(-1e5, 1e5)
        frames = signal.unfold(-1, self.width, self.step)
        frames = frames - frames.mean(-1, keepdim=True)
        ft = torch.fft.rfft(frames * self.window)
        power = (ft.abs().square() / self.width) @ self.bank
        logp = power.clamp_min(1e-7).log()
        sigma = power[..., 12:19]
        prob = sigma / sigma.sum(-1, keepdim=True).clamp_min(1e-7)
        ridge = (prob * self.sigma_freq).sum(-1, keepdim=True)
        spread = (prob * (self.sigma_freq - ridge).square()).sum(-1, keepdim=True).clamp_min(1e-7).sqrt()
        prominence = logp[..., 12:19].amax(-1, keepdim=True) - .5 * (logp[..., 10:11] + logp[..., 19:20])
        speed = torch.diff(ridge, dim=-2, prepend=ridge[..., :1, :])
        # A signed low-frequency trough, its subsequent positive component and local curvature.
        low = torch.fft.irfft(ft * self.low_filter, n=self.width)
        low = low[..., self.width // 4: 3 * self.width // 4]
        chunks = low.reshape(*low.shape[:-1], 8, -1).mean(-1)
        rms = low.square().mean(-1, keepdim=True).clamp_min(1e-7).sqrt()
        form = chunks / rms.clamp_min(.01)
        low_min = (-low.amin(-1, keepdim=True)).clamp_min(0)
        low_max = low.amax(-1, keepdim=True).clamp_min(0)
        extrema = torch.cat((low_min.log1p(), low_max.log1p(), rms.log1p(),
                             (low_max - low_min) / (rms + .01),
                             (form[..., 3:6] - form[..., :3]).mean(-1, keepdim=True),
                             (form[..., 2:] - 2 * form[..., 1:-1] + form[..., :-2]).abs().amax(-1, keepdim=True)), -1)
        feat = torch.cat((logp, ridge, spread, prominence, speed, form, extrema), -1)
        return feat.transpose(-1, -2) * valid[:, :, None, None]


class SleepRhythmHead(nn.Module):
    def __init__(self, channels, width, public_width, classes, method):
        super().__init__()
        dims = list(range(24))
        if method in ("ridge", "fuse"):
            dims.extend(range(24, 28))
        if method in ("motif", "fuse"):
            dims.extend(range(28, width))
        self.register_buffer("dims", torch.tensor(dims))
        self.register_buffer("mean", torch.zeros(1, channels, width, 1))
        self.register_buffer("scale", torch.ones(1, channels, width, 1))
        self.register_buffer("pm", torch.zeros(public_width))
        self.register_buffer("ps", torch.ones(public_width))
        self.input = nn.Sequential(nn.Conv1d(channels * len(dims), 88, 1), nn.GroupNorm(8, 88), nn.GELU())
        self.temporal = nn.ModuleList([
            nn.Sequential(nn.Conv1d(88, 88, 5, dilation=d, padding=2*d, groups=88),
                          nn.GroupNorm(8, 88), nn.Conv1d(88, 128, 1), nn.GELU(),
                          nn.Dropout(.10), nn.Conv1d(128, 88, 1)) for d in (1, 2, 4, 8)])
        self.gate = nn.Conv1d(88, 5, 1)
        self.pub = nn.Sequential(nn.Dropout(.25), nn.Linear(public_width, 96), nn.LayerNorm(96), nn.GELU())
        self.classify = nn.Sequential(nn.Linear(88*8+96, 176), nn.LayerNorm(176), nn.GELU(),
                                      nn.Dropout(.33), nn.Linear(176, classes))

    def forward(self, local, public, valid):
        local = ((local.float() - self.mean) * self.scale).clamp(-7,7)
        valid = valid[:, :, None, None]
        if self.training:
            keep = torch.rand((len(local), local.shape[1], 1, 1), device=local.device) > .055
            local = local + torch.randn_like(local[..., :1]) * .08
            valid = valid & keep
        z = self.input((local * valid)[:, :, self.dims].flatten(1, 2))
        for layer in self.temporal:
            z = z + layer(z)
        attention = self.gate(z).softmax(-1) @ z.transpose(1, 2)
        pooled = torch.cat((attention.flatten(1), z.mean(-1), z.std(-1, unbiased=False), z.amax(-1)), dim=1)
        pub = self.pub(((public.float() - self.pm) * self.ps).clamp(-7,7))
        return self.classify(torch.cat((pooled, pub), dim=1))
