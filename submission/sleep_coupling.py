"""Sleep staging descriptors for slow oscillations, spindles and within-window spatial contrasts."""
import torch
from torch import nn
from torch.nn import functional as F

from sleep_events import EventFrames


class SleepCouplingFrames(nn.Module):
    def __init__(self, info):
        super().__init__()
        self.events = EventFrames(info)
        self.channels = self.events.channels
        self.frames = self.events.frames
        self.feature_count = self.events.feature_count + 13
        self.length = info['input_shapes'][0][1]
        hz = torch.fft.rfftfreq(self.length, 1 / info['sampling_rate_hz'])
        ranges = ((.35, 1.4, 8.), (10.5, 12.8, 3.), (12.8, 15.8, 3.))
        bands = torch.stack([torch.sigmoid((hz - lo) * edge) * torch.sigmoid((hi - hz) * edge)
                             for lo, hi, edge in ranges])
        bands[:, 1:] *= 2
        if self.length % 2 == 0:
            bands[:, -1] *= .5
        self.register_buffer('analytic_bands', bands)

    def forward(self, raw, mask):
        base = self.events(raw, mask)
        valid = mask[:, :, None, None]
        energy = base[:, :, :self.events.bands]
        spatial = (energy * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
        relative = energy - spatial
        regions = torch.stack((relative[:, :, :2].mean(2), relative[:, :, 2],
                               relative[:, :, 3], relative[:, :, 5:7].mean(2)), dim=2)
        ratios = torch.stack((energy[:, :, 5] - energy[:, :, 3], energy[:, :, 6] - energy[:, :, 7],
                              energy[:, :, 2] - energy[:, :, 3]), dim=2)

        x = torch.nan_to_num(raw.float(), nan=0., posinf=0., neginf=0.).clamp(-1e5, 1e5)
        x = (x - x.mean(-1, keepdim=True)) * mask[:, :, None]
        spectrum = torch.fft.rfft(x)[:, :, None] * self.analytic_bands
        analytic = torch.fft.ifft(F.pad(spectrum, (0, self.length - spectrum.shape[-1])))
        phase = analytic[:, :, :1] / analytic[:, :, :1].abs().clamp_min(.01)
        spindle = analytic[:, :, 1:].abs()
        # The local phase-amplitude statistic uses roughly three seconds around each in-window subframe.
        kernel = max(1, round(self.frames / 10)) | 1
        def local_average(v):
            pooled = F.adaptive_avg_pool1d(v.flatten(1, 2), self.frames)
            pooled = F.avg_pool1d(pooled, kernel, stride=1, padding=kernel // 2, count_include_pad=False)
            return pooled.reshape(len(raw), self.channels, -1, self.frames)
        amplitude = local_average(spindle).clamp_min(.01)
        real = local_average(phase.real * spindle) / amplitude
        imag = local_average(phase.imag * spindle) / amplitude
        coupling = torch.cat((real, imag, (real.square() + imag.square()).sqrt()), dim=2)
        return torch.cat((base, regions, ratios, coupling), dim=2) * valid
