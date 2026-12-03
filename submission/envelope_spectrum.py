"""Native-rate analytic band envelopes and their modulations inside one 2 s EEG window."""
import torch
from torch import nn
from torch.nn import functional as F
from spectrogram import Spectrogram, SpectrumHead


CARRIERS = ((.5,3), (3,6), (6,8), (8,10), (10,12), (12,15), (15,19), (19,23), (23,27),
            (27,32), (32,39), (39,46), (46,55), (55,70), (70,95), (95,140), (140,240), (240,450))


class EnvelopeSpectrogram(nn.Module):
    def __init__(self, info, mode):
        super().__init__()
        if info["dataset"]!="reliability_02" or info["input_shapes"]!=[[1,2000]] or info["sampling_rate_hz"]!=1000:
            raise ValueError("The registered envelope filter bank expects the 1 kHz univariate reliability window")
        if mode not in ("burst","modulation"):
            raise ValueError(mode)
        self.mode=mode
        self.native=Spectrogram(info)
        self.pad=500
        width=info["input_shapes"][0][1]+2*self.pad
        hz=torch.fft.fftfreq(width,1/1000.)
        centers=torch.tensor([.5*(a+b) for a,b in CARRIERS])[:,None]
        sigma=torch.tensor([(b-a)/2.355 for a,b in CARRIERS])[:,None]
        analytic=2*torch.exp(-.5*((hz[None]-centers)/sigma).square())*(hz[None]>0)
        self.register_buffer("analytic",analytic)
        self.register_buffer("envelope_window",torch.hann_window(200))
        modhz=torch.fft.rfftfreq(200,1/200.)
        modulation=torch.stack([((modhz>=lo)&(modhz<hi)).float() for lo,hi in ((2,8),(8,25),(25,75))])
        self.register_buffer("modulation_bins",modulation)

    def forward(self, raw, mask):
        original=self.native(raw,mask)
        x=(raw.float()*mask[:,:,None]).squeeze(1)
        x=F.pad((x-x.mean(-1,keepdim=True))[:,None],(self.pad,self.pad),mode="reflect")[:,0]
        analytic=torch.fft.ifft(torch.fft.fft(x)[:,None]*self.analytic)
        envelope=analytic.abs()[:,:,self.pad:-self.pad]
        # Demodulation precedes the 5 ms averaging, so high-frequency carriers are preserved.
        env=F.avg_pool1d(envelope,5,5)
        frames=env.unfold(-1,200,50)
        avg=frames.mean(-1,keepdim=True).clamp_min(1e-7)
        # A 20 ms envelope peak within the same second detects brief bursts in each carrier.
        peak=frames.unfold(-1,4,2).mean(-1).amax(-1)
        burst=(peak/avg.squeeze(-1)).clamp_min(1.).log()
        fields=[original,burst[:,None]]
        if self.mode=="modulation":
            ev=(frames/avg-1)*self.envelope_window
            power=torch.fft.rfft(ev).abs().square()/self.envelope_window.sum().square()
            modulation=(power@self.modulation_bins.T).clamp_min(1e-7).log()
            fields.append(modulation.permute(0,3,1,2))
        result=torch.cat(fields,1)
        return result*mask[:,None,:,None]


class EnvelopeSpectrumHead(SpectrumHead):
    def __init__(self, info, public_dim, bands, planes):
        super().__init__(info,public_dim,bands)
        if self.left.numel():
            raise ValueError("The envelope head is univariate")
        self.mean=torch.zeros(1,planes,bands,1)
        self.scale=torch.ones_like(self.mean)
        # Keep the initialized published projection and all its downstream weights exactly.
        original=self.project[0]
        rng=torch.random.get_rng_state()
        wide=nn.Conv2d(planes,original.out_channels,1,bias=False)
        torch.random.set_rng_state(rng)
        with torch.no_grad():
            wide.weight.zero_()
            wide.weight[:,:1].copy_(original.weight)
        self.project[0]=wide
        self.fixed_pool=None

    def forward(self, spectrum, public):
        x=((spectrum.float()-self.mean)*self.scale).clamp(-8,8)
        if self.training:
            x=x+torch.randn_like(x[:,:1,:1,:1])*.16+torch.randn_like(x[:,:1,:,:1])*.10
        projected=self.project(x)
        pooled=self.fixed_pool(projected) if self.training and self.fixed_pool is not None else F.adaptive_avg_pool2d(projected,(4,3))
        h=self.local(pooled)
        p=self.public(((public-self.pm)*self.ps).clamp(-8,8))
        return self.head(torch.cat((h,p),dim=1))
