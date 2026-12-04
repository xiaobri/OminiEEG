"""Within-window envelope modulation and phase agreement across available sleep electrodes."""
import torch
from torch import nn
from torch.nn import functional as F

from sleep_events import EventHead
from sleep_montage import BipolarSleepFrames


class CascadeFrames(nn.Module):
    def __init__(self, info):
        super().__init__()
        self.base = BipolarSleepFrames(info)
        self.channels, self.frames = self.base.channels, self.base.frames
        self.feature_count = self.base.feature_count + 12 + 12
        fs = float(info["sampling_rate_hz"])
        self.n = info["input_shapes"][0][1]
        self.pad = round(2*fs)
        self.reduced_size = round(self.n * 15 / fs)
        if self.reduced_size != self.frames*5:
            raise ValueError("Expected five envelope samples per sleep event frame")
        centers = torch.tensor([2., 7., 12.5, 18.])[:,None]
        bandwidth = torch.tensor([1.1, 2., 1.8, 3.])[:,None]
        hz = torch.fft.fftfreq(self.n + 2*self.pad, 1/fs)
        carrier = 2*torch.exp(-.5*((hz[None]-centers)/bandwidth).square())*(hz[None]>0)
        self.register_buffer("carrier", carrier)
        self.envelope_pad = 30
        rate = self.reduced_size / (self.n/fs)
        mhz = torch.fft.rfftfreq(self.reduced_size+2*self.envelope_pad, 1/rate)
        filters = [torch.sigmoid((mhz-a)*s)*torch.sigmoid((b-mhz)*s)*(mhz>0)
                   for a,b,s in ((.2,.65,12),(.65,1.8,7),(1.8,4.5,4))]
        self.register_buffer("modulation", torch.stack(filters))

    def forward(self, raw, mask):
        native = self.base(raw,mask)
        first,second = self.base.first,self.base.second
        valid = torch.cat((mask, mask[:,first] & mask[:,second]),1)
        x = torch.nan_to_num(raw.float(),nan=0.,posinf=0.,neginf=0.).clamp(-1e5,1e5) * mask[:,:,None]
        x = torch.cat((x,x[:,first]-x[:,second]),1) * valid[:,:,None]
        x = F.pad(x-x.mean(-1,keepdim=True),(self.pad,self.pad),mode="reflect")
        wave = torch.fft.ifft(torch.fft.fft(x)[:,:,None]*self.carrier)
        wave = wave[...,self.pad:-self.pad]
        amplitude = wave.abs()
        envelope = F.adaptive_avg_pool1d(amplitude.flatten(1,2),self.reduced_size).unflatten(1,(self.channels,4))
        avg = envelope.mean(-1,keepdim=True).clamp_min(1e-4)
        contrast = (envelope/avg).clamp(0,12)-1.
        extended = F.pad(contrast.flatten(1,2),(self.envelope_pad,)*2,mode="reflect")
        spectrum = torch.fft.rfft(extended).unsqueeze(-2) * self.modulation
        modulated = torch.fft.irfft(spectrum, n=extended.shape[-1])[...,self.envelope_pad:-self.envelope_pad]
        cascade = modulated.square().unfold(-1,5,5).mean(-1).clamp_min(1e-7).log()
        cascade = cascade.reshape(len(x),self.channels,12,self.frames)
        # Use only other measured electrodes for a measured channel; derived bipolar leads use all
        # measured electrodes. This prevents self-coherence or duplicate derived leads in the reference.
        measured = mask.shape[1]
        unit = wave / amplitude.clamp_min(1e-5)
        avg_unit = unit[:,:measured].sum(1,keepdim=True)
        zeros = torch.zeros_like(unit[:,measured:])
        other = avg_unit - torch.cat((unit[:,:measured],zeros),1)
        other = other / other.abs().clamp_min(1e-4)
        phase = unit * other.conj()
        bands = torch.cat((phase.real, phase.imag, phase.real.square()-phase.imag.square()),2)
        spatial = F.adaptive_avg_pool1d(bands.flatten(1,2),self.frames).unflatten(1,(self.channels,12))
        return torch.cat((native,cascade,spatial),2) * valid[:,:,None,None]


class CascadeHead(EventHead):
    def __init__(self, channels, width, public_dim, classes, variant):
        parent_width = 23
        super().__init__(channels, parent_width, public_dim, classes)
        if width != parent_width + 24 or variant not in ("cascade","synchrony","both"):
            raise ValueError((width,variant))
        included = list(range(parent_width))
        if variant in ("cascade","both"):
            included.extend(range(parent_width, parent_width+12))
        if variant in ("synchrony","both"):
            included.extend(range(parent_width+12, width))
        self.register_buffer("included",torch.tensor(included))
        self.mu = torch.zeros(1,channels,width,1)
        self.inv = torch.ones(1,channels,width,1)
        original = self.input[0]
        with torch.random.fork_rng(devices=[]):
            extended = nn.Conv1d(channels*len(included),original.out_channels,1)
        with torch.no_grad():
            extended.weight.zero_()
            extended.weight.view(original.out_channels,channels,len(included),1)[:,:,:parent_width].copy_(
                original.weight.view(original.out_channels,channels,parent_width,1))
            extended.bias.copy_(original.bias)
        self.input[0] = extended

    def select_inputs(self, local):
        return local.index_select(2,self.included)
