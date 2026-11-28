"""Single-window CBraMod adapters for second-order pooling and feature transport."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class WindowFeatures(nn.Module):
    """Per-window frozen CBraMod patch features and band-specific EEG power."""
    def __init__(self, info):
        super().__init__()
        channels,length=info['input_shapes'][0]
        self.regions=min(channels,10)
        self.segments=min(3,max(1,round(length/info['sampling_rate_hz'])))
        self.fs=info['sampling_rate_hz']
        self.sensors=min(24,channels)
        self.register_buffer('sensors_idx',torch.linspace(0,channels-1,self.sensors).round().long())
        p=torch.arange(200,dtype=torch.float32)+.5
        basis=torch.cos(p[:,None]*torch.arange(1,33,dtype=torch.float32)[None,:]*math.pi/200)*math.sqrt(2/200)
        self.register_buffer('basis',basis)
        upper=torch.fft.rfftfreq(length,1/self.fs)
        bands=[(.5,4),(4,8),(8,13),(13,22),(22,35),(35,48),(48,80)]
        filt=torch.stack([((upper>=lo)&(upper<hi)).float() for lo,hi in bands])
        self.register_buffer('filters',filt/filt.sum(1,keepdim=True).clamp_min(1))
        self.register_buffer('window',torch.hann_window(length))
        self.side_size=self.sensors*8
        self.token_count=self.regions*self.segments

    def forward(self,public,raw,mask):
        grid=public.reshape(len(raw),2,200,self.regions,self.segments)
        tokens=grid.permute(0,3,4,1,2).float() @ self.basis
        tokens=tokens.flatten(-2).reshape(len(raw),self.token_count,64)
        x=torch.nan_to_num(raw[:,self.sensors_idx].float(),nan=0.,posinf=0.,neginf=0.).clamp(-1e5,1e5)
        x=(x-x.mean(-1,keepdim=True))*mask[:,self.sensors_idx,None]
        px=torch.fft.rfft(x*self.window).abs().square()/self.window.square().sum()
        band=torch.log1p((px @ self.filters.T).clamp_min(0))
        return tokens,torch.cat((band,x.std(-1,keepdim=True).log1p()),-1).flatten(1)


def log_spd(matrix):
    # Three-node Gauss-Legendre quadrature of log(A)=(A-I) integral_0^1 (I+t(A-I))^-1 dt.
    width=matrix.shape[-1]
    eye=torch.eye(width,device=matrix.device,dtype=matrix.dtype)
    diff=matrix-eye
    total=0
    for node,weight in ((.1127016654,5/18),(.5,8/18),(.8872983346,5/18)):
        total=total+weight*torch.linalg.solve(eye+node*diff,diff)
    return (total+total.transpose(-1,-2))*.5


class GeometryPool(nn.Module):
    """Fit one SPD descriptor to each token, then pool the log-coordinate dispersion across tokens."""
    def __init__(self,token_width,compact):
        super().__init__()
        self.dim=4 if compact else 6
        self.project=nn.Linear(token_width,self.dim*6)
        rows,cols=torch.triu_indices(self.dim,self.dim)
        self.register_buffer('rows',rows)
        self.register_buffer('cols',cols)
        d=len(rows)+self.dim
        self.compress=nn.Linear(d,12)
        self.size=d+78
        r,c=torch.triu_indices(12,12)
        self.register_buffer('outer_rows',r)
        self.register_buffer('outer_cols',c)

    def forward(self,tokens):
        xs=self.project(tokens).reshape(*tokens.shape[:2],6,self.dim)
        mean=xs.mean(-2)
        xc=xs-mean.unsqueeze(-2)
        cov=xc.transpose(-2,-1) @ xc/5
        trace=cov.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True).unsqueeze(-1).clamp_min(1e-4)
        cov=.7*cov/trace+.3*torch.eye(self.dim,device=xs.device)
        tang=log_spd(cov)
        units=torch.cat((mean,tang[...,self.rows,self.cols]),-1)
        pool=units.mean(1)
        z=self.compress(units)
        z=z-z.mean(1,keepdim=True)
        upper=z.transpose(1,2) @ z/max(z.shape[1]-1,1)
        upper=log_spd(upper+.25*torch.eye(12,device=xs.device))
        return torch.cat((pool,upper[:,self.outer_rows,self.outer_cols]),-1)


class TransportPool(nn.Module):
    """Entropic transport from single-window tokens to supervised learned reference prototypes."""
    def __init__(self,width,prototypes,segments):
        super().__init__()
        self.reference=nn.Parameter(torch.randn(prototypes,width)*.1)
        self.query=nn.Linear(width,width)
        self.segments=segments
        self.size=prototypes*width

    def forward(self,tokens):
        p=self.reference.shape[0]
        mapped=F.normalize(self.query(tokens),dim=-1)
        cost=1-mapped @ F.normalize(self.reference,dim=-1).T
        if self.segments>1:
            clock=torch.arange(tokens.shape[1],device=tokens.device).remainder(self.segments)/(self.segments-1)
            locations=torch.linspace(0,1,p,device=tokens.device)
            cost=cost+.2*(clock[:,None]-locations[None,:]).square()
        plan=torch.exp(-cost/.22).clamp_min(1e-8)
        for _ in range(5):
            plan=plan/plan.sum(-1,keepdim=True).clamp_min(1e-8)/tokens.shape[1]
            plan=plan/plan.sum(1,keepdim=True).clamp_min(1e-8)/p
        pool=(plan.transpose(1,2)@tokens)*p
        rebuilt=(plan @ pool)*tokens.shape[1]
        consistency=F.smooth_l1_loss(rebuilt,tokens)
        return pool.flatten(1),consistency


class TokenClassifier(nn.Module):
    def __init__(self, features, classes, method, width=64, dropout=.24):
        super().__init__()
        self.kind=method
        self.register_buffer('center',torch.zeros(features.token_count,64))
        self.register_buffer('invscale',torch.ones_like(self.center))
        self.register_buffer('side_center',torch.zeros(features.side_size))
        self.register_buffer('side_invscale',torch.ones_like(self.side_center))
        self.encode=nn.Sequential(nn.Linear(64,width),nn.LayerNorm(width),nn.GELU())
        self.position=nn.Parameter(torch.zeros(features.token_count,width))
        self.side=nn.Sequential(nn.Linear(features.side_size,48),nn.LayerNorm(48),nn.GELU())
        flat=width*2+48
        self.geometric=method.startswith('rhop') or method.startswith('geo_ot')
        self.transport=method.startswith('flow') or method.startswith('geo_ot')
        if self.geometric:
            self.spd=GeometryPool(width,compact=method.endswith('small'))
            flat+=self.spd.size
        if self.transport:
            self.ot=TransportPool(width,4,features.segments)
            flat+=self.ot.size
        self.head=nn.Sequential(nn.LayerNorm(flat),nn.Dropout(dropout),nn.Linear(flat,width*2),
                                nn.LayerNorm(width*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(width*2,classes))

    def forward(self,tokens,side):
        tokens=((tokens.float()-self.center)*self.invscale).clamp(-9,9)
        side=((side.float()-self.side_center)*self.side_invscale).clamp(-9,9)
        h=self.encode(tokens)+self.position
        components=[h.mean(1),h.amax(1),self.side(side)]
        penalty=h.new_zeros(())
        if self.geometric:components.append(self.spd(h))
        if self.transport:
            aligned,penalty=self.ot(h)
            components.append(aligned)
        return self.head(torch.cat(components,1)),penalty
