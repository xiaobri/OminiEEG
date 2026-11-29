"""Single-window spectral power, relative power and time variation for a CBraMod task head."""
import re

import torch
from torch import nn


class BandContrast(nn.Module):
    def __init__(self, info):
        super().__init__()
        channels, samples = info["input_shapes"][0]
        names = [name.upper().removeprefix("EEG ").strip(". ") for name in info["channel_names"]]
        pick = torch.linspace(0, channels - 1, min(40, channels)).round().long()
        self.register_buffer("pick", pick)
        pairs = []
        if info["dataset"].startswith("sleep_"):
            for i, name in enumerate(names):
                match = re.fullmatch(r"([FC])(\d+)-([A-Z]+\d+)", name)
                if match:
                    location, number, reference = match.groups()
                    partner = ("C" if location == "F" else "O")
                    for j, other in enumerate(names):
                        right = re.fullmatch(partner + r"(\d+)-" + reference, other)
                        if right and int(right.group(1)) % 2 == int(number) % 2:
                            pairs.append((i, j))
        else:
            for i, name in enumerate(names):
                match = re.fullmatch(r"([A-Z]+)([13579])", name)
                if match:
                    other = match[1] + str(int(match[2]) + 1)
                    if other in names:
                        pairs.append((i, names.index(other)))
        self.register_buffer("first", torch.tensor([i for i, _ in pairs], dtype=torch.long))
        self.register_buffer("second", torch.tensor([j for _, j in pairs], dtype=torch.long))
        rate = info["sampling_rate_hz"]
        self.lengths = sorted({min(samples, round(rate * seconds)) for seconds in (1.0, 3.0)})
        bands = ((.3, 1.5), (1.5, 4), (4, 6), (6, 8), (8, 10), (10, 12),
                 (12, 14), (14, 16), (16, 22), (22, 30), (30, 42), (42, 55),
                 (55, 75), (75, 95), (95, 140), (140, 240), (240, 450))
        for i, width in enumerate(self.lengths):
            freq = torch.fft.rfftfreq(width, 1 / rate)
            bank = torch.stack([(freq >= lo) & (freq < hi) for lo, hi in bands], dim=1)
            bank = bank[:, bank.any(0)].float()
            self.register_buffer(f"bank_{i}", bank / bank.sum(0))
            self.register_buffer(f"window_{i}", torch.hann_window(width))

    def forward(self, raw, mask):
        raw = torch.nan_to_num(raw.float(), nan=0., posinf=0., neginf=0.).clamp(-1e5, 1e5)
        derived = raw[:, self.first] - raw[:, self.second]
        valid = torch.cat((mask[:, self.pick], mask[:, self.first] & mask[:, self.second]), dim=1)
        voltage = torch.cat((raw[:, self.pick], derived), dim=1) * valid[:, :, None]
        result = []
        for i, width in enumerate(self.lengths):
            frames = voltage.unfold(-1, width, max(1, width // 2))
            centered = frames - frames.mean(-1, keepdim=True)
            spectrum = torch.fft.rfft(centered * getattr(self, f"window_{i}")).abs().square() / width
            energy = (spectrum @ getattr(self, f"bank_{i}")).clamp_min(1e-8).log()
            avg = energy.mean(2)
            relative = avg - avg.mean(-1, keepdim=True)
            regional = avg - (avg * valid[:, :, None]).sum(1, keepdim=True) / valid.sum(1).clamp_min(1)[:, None, None]
            values = [avg, relative, regional]
            if energy.shape[2] > 1:
                values.extend((energy.std(2, unbiased=False), energy.amax(2) - avg))
            for field in values:
                result.append((field * valid[:, :, None]).flatten(1))
        return torch.cat(result, dim=1)


class BandClassifier(nn.Module):
    def __init__(self, width, public_width, classes):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.register_buffer("public_center", torch.zeros(public_width))
        self.register_buffer("public_scale", torch.ones(public_width))
        self.sensor = nn.Sequential(nn.Dropout(.16), nn.Linear(width, 192), nn.LayerNorm(192), nn.GELU())
        self.public = nn.Sequential(nn.Dropout(.28), nn.Linear(public_width, 96), nn.LayerNorm(96), nn.GELU())
        self.output = nn.Sequential(nn.Dropout(.32), nn.Linear(288, 128), nn.LayerNorm(128),
                                    nn.GELU(), nn.Dropout(.24), nn.Linear(128, classes))

    def forward(self, features, public):
        x = ((features.float() - self.center) * self.scale).clamp(-6, 6)
        p = ((public.float() - self.public_center) * self.public_scale).clamp(-6, 6)
        return self.output(torch.cat((self.sensor(x), self.public(p)), dim=1))
