"""Delay-embedded task discriminant analysis with harmonic projections fitted on source subjects."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TaskDiscriminant(nn.Module):
    def __init__(self, info, method):
        super().__init__()
        self.sample_rate = info['sampling_rate_hz']
        self.classes = len(info['label_values'])
        self.lags = (0, 2, 5, 9) if 'wide' in method else (0, 1, 3, 6)
        if 'dense' in method:self.lags=(0,1,2,3,4,6,8)
        self.latency_features = 'shiftbank' in method
        self.phase_features = 'phasebank' in method
        self.start = round((.23 if 'late' in method else .10) * self.sample_rate)
        self.length = info['input_shapes'][0][1] - self.start - max(self.lags)
        width = 6 * len(self.lags)
        self.register_buffer('harmonics', torch.zeros(self.classes, self.length, 10))
        self.register_buffer('basis', torch.zeros(5, width, 6))
        self.register_buffer('templates', torch.zeros(self.classes, 5, 6, self.length))
        self.register_buffer('near', torch.zeros(self.classes, 4, dtype=torch.long))
        self.aligned_phase = None
        if 'subjectphase' in method:
            from source_phase import SourcePhaseTemplate
            self.aligned_phase = SourcePhaseTemplate(self.classes, self.length)

    def delayed(self, population, raw, masks):
        signal = population.transform.mT @ population.bank(raw, masks)
        slices = [signal[..., self.start + lag:self.start + lag + self.length] for lag in self.lags]
        z = torch.cat(slices, dim=-2)
        return z - z.mean(-1, keepdim=True)

    @torch.no_grad()
    def fit_source(self, existing, raw, masks, labels, groups, rows):
        device = self.basis.device
        frequency = existing.canonical.base.reference_frequencies().double()
        time = torch.arange(self.length, device=device) / self.sample_rate
        angles = 2 * math.pi * frequency[:, None, None] * torch.arange(1, 6, device=device) * time[:, None]
        harmonic, _ = torch.linalg.qr(torch.cat((angles.sin(), angles.cos()), dim=-1))
        self.harmonics.copy_(harmonic)
        self.near.copy_(torch.cdist(frequency[:, None], frequency[:, None]).argsort(-1)[:, 1:5])
        width = self.basis.shape[1]
        means = torch.zeros(self.classes, 5, width, self.length, dtype=torch.float64, device=device)
        cov = torch.zeros(5, width, width, dtype=torch.float64, device=device)
        people = np.unique(groups[rows])
        for person in people:
            subject = rows[groups[rows] == person]
            count = torch.as_tensor(np.bincount(labels[subject], minlength=self.classes), device=device)
            if not count.all():
                raise ValueError('Every source subject needs trials for all targets')
            for offset in range(0, len(subject), 48):
                ix = subject[offset:offset + 48]
                target = torch.as_tensor(labels[ix], device=device)
                z = self.delayed(existing.population, torch.as_tensor(raw[ix], device=device),
                                 torch.as_tensor(masks[ix], device=device)).double()
                harmonic_z = z @ harmonic[target, None]
                weights = count[target].double().reciprocal() / (len(people) * self.classes)
                means.index_add_(0, target, z * (weights * self.classes)[:, None, None, None])
                cov += ((z @ z.mT + harmonic_z @ harmonic_z.mT) * weights[:, None, None, None]).sum(0)
        harmonic_means = means @ harmonic[:, None]
        # The augmented epoch concatenates the raw delay signal and its class-harmonic projection.
        projected = harmonic_means @ harmonic[:, None].mT
        centered_raw = means - means.mean(0)
        centered_proj = projected - projected.mean(0)
        between = (centered_raw @ centered_raw.mT + centered_proj @ centered_proj.mT).mean(0)
        within = cov - (means @ means.mT + harmonic_means @ harmonic_means.mT).mean(0)
        ridge = within.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-6)
        eig, vec = torch.linalg.eigh(.9 * within + .1 * ridge[:, None, None] * torch.eye(width, device=device))
        white = (vec * eig.clamp_min(1e-7).rsqrt()[:, None, :]) @ vec.mT
        _, directions = torch.linalg.eigh(white @ between @ white)
        basis = white @ directions[..., -6:]
        self.basis.copy_(basis)
        self.templates.copy_(basis.mT @ centered_raw)
        if self.aligned_phase is not None:
            self.aligned_phase.fit(self, existing, raw, masks, labels, groups, rows)

    def descriptors(self, population, raw, masks):
        signal = self.basis.mT @ self.delayed(population, raw, masks)
        template = self.templates
        outputs = []
        for rank in (2, 6):
            x = signal[:, :, -rank:]
            h = template[:, :, -rank:]
            xc = torch.einsum('bfrt,ktq->bkfrq', x, self.harmonics)
            hc = torch.einsum('kfrt,ktq->kfrq', h, self.harmonics)
            template_power = hc.square().sum((-2, -1)).clamp_min(1e-8)
            window_power = xc.square().sum((-2, -1)).clamp_min(1e-8)
            harmonic_corr = (xc * hc).sum((-2, -1)) / (window_power * template_power).sqrt()
            raw_corr = torch.einsum('bfn,kfn->bkf', F.normalize(x.flatten(-2), dim=-1),
                                    F.normalize(h.flatten(-2), dim=-1))
            outputs.extend((raw_corr, harmonic_corr, window_power / x.square().sum((-2, -1))[:, None].clamp_min(1e-8)))
            if self.latency_features:
                pad=max(2,round(.025*self.sample_rate))
                cropped=F.normalize(h[...,pad:-pad].flatten(-2),dim=-1)
                aligned=[]
                for delay in (-pad,-pad//2,0,pad//2,pad):
                    view=x[...,pad+delay:self.length-pad+delay]
                    aligned.append(torch.einsum('bfn,kfn->bkf',F.normalize(view.flatten(-2),dim=-1),cropped))
                scores=torch.stack(aligned,dim=-1)
                outputs.extend((scores.amax(-1),scores.mean(-1),scores[...,0]-scores[...,-1]))
            if self.phase_features:
                signal_c=torch.complex(xc[...,:5],xc[...,5:])
                template_c=torch.complex(hc[...,:5],hc[...,5:])
                similarity=(signal_c*template_c.conj()).sum(-2)
                energy=(signal_c.abs().square().sum(-2)*template_c.abs().square().sum(-2)).clamp_min(1e-8).sqrt()
                normalized=similarity/energy
                outputs.extend((normalized.real.flatten(2),normalized.abs().flatten(2)))
        if self.aligned_phase is not None:
            outputs.append(self.aligned_phase(signal))
        return torch.cat(outputs, dim=-1)
