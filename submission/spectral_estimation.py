"""Single-window cross spectra and tapered covariance shrinkage for short EEG records."""
import math

import torch


BANDS = ((1.,4.), (4.,8.), (8.,12.), (12.,16.), (16.,23.), (23.,32.), (32.,47.))


def tapered_covariance(centered, fs):
    length = centered.shape[-1]
    frequencies = torch.fft.rfftfreq(length, 1/fs, device=centered.device)
    bands = torch.stack([torch.sigmoid((frequencies-low)*1.6)*torch.sigmoid((high-frequencies)*1.6)
                         for low,high in BANDS])
    scale = torch.full_like(frequencies, 2.)
    scale[0] = 1
    if length % 2 == 0:
        scale[-1] = 1
    filters = bands * (scale / length).sqrt()
    position = (torch.arange(length,device=centered.device,dtype=centered.dtype)+1) * (math.pi/(length+1))
    total = None
    for index in (1,2,3):
        taper = (index*position).sin() * math.sqrt(2/(length+1))
        z = torch.fft.rfft(centered*taper)[:,None] * filters[None,:,None]
        value = z.real @ z.real.mT + z.imag @ z.imag.mT
        total = value if total is None else total+value
    return total/3


def shrink_covariance(cov, mask, samples, fs):
    # Apply a regularized OAS-style estimate to correlation so observed powers stay unchanged.
    diagonal = cov.diagonal(dim1=-1,dim2=-2)
    inverse = diagonal.clamp_min(1e-9).rsqrt()
    corr = cov * inverse[...,None] * inverse[...,None,:]
    p = mask.sum(-1).float().clamp_min(2)[:,None]
    trace = corr.diagonal(dim1=-1,dim2=-2).sum(-1)
    squared = corr.square().sum((-2,-1))
    effective = cov.new_tensor([min(samples,max(4.,2*samples*(hi-lo)/fs)) for lo,hi in BANDS])
    numerator = (1-2/p)*squared + trace.square()
    denominator = (effective[None]+1-2/p)*(squared-trace.square()/p)
    fraction = .5*(numerator/denominator.clamp_min(1e-8)).clamp(0,1)
    return cov + fraction[...,None,None]*(torch.diag_embed(diagonal)-cov)
