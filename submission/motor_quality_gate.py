"""Motor channel reliability estimated from the current presented window alone."""
import math

import torch
from torch import nn

from montage import Montage
from motor_neighborhood import MotorNeighborhood


MODES=("softlead","slowdrift","qualitynet","qualitygrid")


class QualityGate(nn.Module):
    def __init__(self,info,kind):
        super().__init__()
        self.kind=kind
        rate=info["sampling_rate_hz"];self.length=info["input_shapes"][0][1]
        hz=torch.fft.rfftfreq(self.length,1/rate)
        self.register_buffer("slow",torch.sigmoid((3.7-hz)*2.)*torch.sigmoid((hz-.20)*5.),persistent=False)
        self.register_buffer("rhythm",((hz>=6)&(hz<32)).float(),persistent=False)
        self.register_buffer("line",(((hz>48)&(hz<52))|((hz>58)&(hz<62))).float(),persistent=False)
        if kind in ("qualitynet","qualitygrid"):
            self.gate=nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,2))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self,x,mask):
        with torch.autocast(device_type=x.device.type,enabled=False):
            x=torch.nan_to_num(x.float())*mask.unsqueeze(-1)
            centered=x-x.mean(-1,keepdim=True)
            rms=centered.square().mean(-1).clamp_min(1e-8).sqrt()
            median=rms.masked_fill(~mask,torch.nan).nanmedian(dim=1,keepdim=True).values
            reference=torch.nan_to_num(median,nan=1.).clamp_min(1e-4)
            relative=(rms/reference).clamp(.01,100.)
            if self.kind=="softlead":
                factor=(math.sqrt(1.0+1./9.)/(1.+relative.square()/9.).sqrt()).clamp(max=1.)
                return x*factor[:,:,None]
            spectrum=torch.fft.rfft(centered)
            power=spectrum.abs().square()
            reference=(power*self.rhythm).sum(-1).clamp_min(1e-6)
            low=((power*self.slow.square()).sum(-1).clamp_min(1e-6)/reference).log().clamp(-7.,7.)
            slow_wave=torch.fft.irfft(spectrum*self.slow,n=self.length)
            if self.kind=="slowdrift":
                gain=.75*torch.sigmoid(low-.5)
                return (x-gain.unsqueeze(-1)*slow_wave)*mask.unsqueeze(-1)
            mains=((power*self.line).sum(-1).clamp_min(1e-6)/reference).log().clamp(-8.,4.)
            normalized=centered/rms[:,:,None]
            tail=(normalized.abs()-3.).clamp(0.,8.).mean(-1)
            inputs=torch.stack((relative.log(),low,mains,tail*12),-1)
            lead,drift=self.gate(inputs).tanh().unbind(-1)
            return (x+.70*drift.unsqueeze(-1)*slow_wave)*(.75*lead).exp().unsqueeze(-1)*mask.unsqueeze(-1)


class QualityMontage(Montage):
    def __init__(self,info,weights,mode):
        super().__init__(info,weights)
        self.quality_gate=QualityGate(info,mode)
        self.local=MotorNeighborhood(info,"gridpool") if mode=="qualitygrid" else None
        if self.local is not None:
            self.initial.zero_().scatter_(1,self.local.order[:self.size,None],1.)

    def forward(self,x,mask):
        x=self.quality_gate(x,mask)
        if self.local is not None:x=self.local.signals(x,mask)
        return super().forward(x,mask)


def create(base,info,weights,recipe):
    from motor_aligned import AlignedMotor
    kind=next((m for m in MODES if m in recipe),None)
    if kind:
        if base!="montage": raise ValueError("The lead quality protocol is for the 64-channel montage task")
        return QualityMontage(info,weights,kind)
    return (Montage if base=="montage" else AlignedMotor)(info,weights)
