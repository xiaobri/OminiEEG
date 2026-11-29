"""Label-preserving augmentation for source motor-imagery trials."""
import numpy as np
import torch


class MotorAugmentation:
    def __init__(self, mode, labels, groups, train, rate):
        self.mode = mode
        self.rate = rate
        self.labels = labels
        self.groups = groups
        self.cells = {}
        if mode == "segment":
            for row in train:
                self.cells.setdefault((groups[row], labels[row]), []).append(int(row))

    def __call__(self, x, mask, rows, raw, masks, rng):
        length = x.shape[-1]
        device = x.device
        if self.mode == "freqshift":
            freq = torch.fft.fft(x - x.mean(-1, keepdim=True))
            gain = torch.zeros(length, device=device)
            gain[0] = 1
            gain[1:(length+1)//2] = 2
            if length % 2 == 0:
                gain[length//2] = 1
            analytic = torch.fft.ifft(freq * gain)
            shift = torch.as_tensor(rng.uniform(-1.4,1.4,len(rows)), device=device, dtype=x.dtype)
            shift *= torch.as_tensor(rng.random(len(rows)) < .45, device=device)
            angle = (2 * torch.pi / self.rate) * shift[:, None] * torch.arange(length,device=device)
            result = (analytic * torch.polar(torch.ones_like(angle),angle)[:,None]).real + x.mean(-1,keepdim=True)
            return torch.where((shift != 0)[:,None,None], result, x)
        other = np.array([rng.choice(self.cells[self.groups[i],self.labels[i]]) for i in rows])
        donor = torch.as_tensor(raw[other], device=device, dtype=x.dtype)
        good = torch.as_tensor(masks[other],device=device) & mask
        span = rng.uniform(.22,.50,len(rows))
        start = rng.uniform(0,1-span)
        at = torch.arange(length,device=device)[None] / length
        lo = torch.as_tensor(start,device=device,dtype=x.dtype)[:,None]
        hi = torch.as_tensor(start+span,device=device,dtype=x.dtype)[:,None]
        blend = torch.minimum((at-lo)/.035,(hi-at)/.035).clamp(0,1)
        enabled = torch.as_tensor(rng.random(len(rows)) < .53,device=device)
        blend = blend[:, None] * (good & enabled[:, None])[:, :, None]
        return x + blend * (donor - x)
