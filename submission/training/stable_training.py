"""Deterministic GPU reductions for the two recipes with measured cross-run variation."""
import torch
from torch.nn import functional as F


class SpectralGridMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.grid = x.shape[-2:]
        return F.adaptive_avg_pool2d(x, (4, 3))

    @staticmethod
    def backward(ctx, grad):
        # The reference CUDA backward atomically adds gradients of overlapping adaptive bins.
        # Each matrix here uses the exact same bin limits and equal weights in a fixed order.
        rows, cols = ctx.grid
        def weights(output, size):
            bins = torch.arange(output, device=grad.device)
            lo = bins * size // output
            hi = ((bins + 1) * size + output - 1) // output
            points = torch.arange(size, device=grad.device)[None]
            return ((points >= lo[:, None]) & (points < hi[:, None])).to(grad.dtype) / (hi - lo)[:, None]
        return weights(4, rows).T @ grad @ weights(3, cols)


def enable(task):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    if task != 'reliability_02':
        return
    import train_spectrum
    from spectrogram import SpectrumHead

    class StableSpectrumHead(SpectrumHead):
        def forward(self, spec, pub):
            x = ((spec.float() - self.mean) * self.scale).clamp(-8, 8)
            if self.training:
                x = x + torch.randn_like(x[:, :, :1, :1]) * .16 + torch.randn_like(x[:, :1, :, :1]) * .10
            delta = x[:, self.left] - x[:, self.right]
            h = self.project(torch.cat((x, delta), dim=1))
            h = self.local(SpectralGridMean.apply(h))
            p = self.public(((pub - self.pm) * self.ps).clamp(-8, 8))
            return self.head(torch.cat((h, p), dim=1))

    # The existing fit entry point instantiates its head from this binding once per training job.
    train_spectrum.SpectrumHead = StableSpectrumHead
