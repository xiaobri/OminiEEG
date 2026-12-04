"""Subsecond sleep-event envelopes and local morphology within one EEG window."""
import fcntl
import hashlib
import inspect
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from neural import compact_public


class EventFrames(nn.Module):
    def __init__(self,info):
        super().__init__()
        channels,n=info['input_shapes'][0]
        fs=info['sampling_rate_hz']
        hz=torch.fft.rfftfreq(n,1/fs)
        bands=((.35,1.25),(1.15,3.8),(3.8,7.8),(7.5,10.5),(10.3,12.5),(12.,14.),(13.5,16.),(15.,21.),(20.,29.),(30.,46.))
        filters=torch.stack([torch.sigmoid((hz-lower)*4)*torch.sigmoid((upper-hz)*4) for lower,upper in bands])
        self.register_buffer('filters',filters)
        self.frames=min(96,max(16,round(n/fs*3)))
        self.channels=channels
        self.bands=len(bands)
        self.feature_count=2*self.bands+3

    def forward(self,signal,mask):
        x=torch.nan_to_num(signal.float(),nan=0.,posinf=0.,neginf=0.).clamp(-1e5,1e5)*mask[:,:,None]
        x=x-x.mean(-1,keepdim=True)
        fq=torch.fft.rfft(x)
        wave=torch.fft.irfft(fq[:,:,None,:]*self.filters,n=x.shape[-1])
        power=F.adaptive_avg_pool1d(wave.flatten(1,2).square(),self.frames)
        peak=F.adaptive_max_pool1d(wave.flatten(1,2).abs(),self.frames)
        power=(power+1e-5).log()
        peak=(peak+.003).log()
        wave=wave[:,:,:3].flatten(1,2)
        low=F.adaptive_max_pool1d(-wave,self.frames)
        high=F.adaptive_max_pool1d(wave,self.frames)
        skew=((high-low)/(high.abs()+low.abs()).clamp_min(.01)).reshape(len(x),self.channels,3,self.frames)
        bands=self.bands
        energy=power.reshape(len(x),self.channels,bands,self.frames)
        bursts=(peak-.5*power).reshape(len(x),self.channels,bands,self.frames)
        return torch.cat((energy,bursts,skew),dim=2)


class EventHead(nn.Module):
    def __init__(self,c,features,pdim,classes=5):
        super().__init__()
        self.register_buffer('mu',torch.zeros(1,c,features,1))
        self.register_buffer('inv',torch.ones(1,c,features,1))
        self.register_buffer('pm',torch.zeros(pdim))
        self.register_buffer('pi',torch.ones(pdim))
        self.input=nn.Sequential(nn.Conv1d(c*features,64,1),nn.BatchNorm1d(64),nn.GELU())
        self.convs=nn.ModuleList([nn.Sequential(nn.Conv1d(64,64,7,padding=3*d,dilation=d,groups=64,bias=False),
                                      nn.BatchNorm1d(64),nn.GELU(),nn.Conv1d(64,64,1),nn.GELU()) for d in (1,3,6)])
        self.gate=nn.Conv1d(64,4,1)
        self.public=nn.Sequential(nn.Dropout(.22),nn.Linear(pdim,80),nn.LayerNorm(80),nn.GELU())
        self.score=nn.Sequential(nn.Dropout(.28),nn.Linear(64*9+80,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.3),nn.Linear(160,classes))

    def select_inputs(self, local):
        return local

    def forward(self,local,pub):
        x=((local.float()-self.mu)*self.inv).clamp(-8,8)
        if self.training:
            x=x+torch.randn_like(x[:,:,:,:1])*.10
            if x.shape[1]>=3:
                keep=torch.rand(len(x),x.shape[1],1,1,device=x.device)>.045
                x=x*keep/.955
        z=self.input(self.select_inputs(x).flatten(1,2))
        for stage in self.convs:z=z+stage(z)
        weights=self.gate(z).softmax(dim=-1)
        attended=(weights@z.transpose(1,2)).flatten(1)
        segment=F.adaptive_avg_pool1d(z,4).flatten(1)
        p=self.public(((pub.float()-self.pm)*self.pi).clamp(-8,8))
        return self.score(torch.cat((attended,segment,z.amax(-1),p),dim=1))


def event_cache(base,extract):
    digest=hashlib.sha256(inspect.getsource(type(extract)).encode()).hexdigest()[:16]
    folder=base.parents[1]/'runs/research20/cache'/digest/base.name
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'events.npy'
    with (folder/'events.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            data=np.load(base/'x.npy',mmap_mode='r')
            masks=np.load(base/'mask.npy',mmap_mode='r')
            tmp=path.with_suffix('.pending')
            arr=np.lib.format.open_memmap(tmp,mode='w+',dtype='float16',shape=(len(data),extract.channels,extract.feature_count,extract.frames))
            with torch.inference_mode():
                for j in range(0,len(data),25):
                    sl=slice(j,j+25)
                    v=extract(torch.tensor(data[sl],device='cuda'),torch.tensor(masks[sl],device='cuda'))
                    if not torch.isfinite(v).all():raise ValueError('Invalid sleep event descriptor')
                    arr[sl]=v.half().cpu().numpy()
            arr.flush()
            del arr
            os.replace(tmp,path)
    return np.load(path,mmap_mode='r')


def fit_events(task,method,base,info,tr,va,seed,dest):
    from train_neural import compact_array
    from methods import sampling
    from recipes import scales
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    if '_wave_' in method:
        from sleep_cascade import CascadeFrames
        mod=CascadeFrames(info).cuda()
    elif method.startswith('event_quality'):
        from quality_events import QualityFrames
        mod=QualityFrames(info).cuda()
    elif method.startswith('event_coupling'):
        from sleep_coupling import SleepCouplingFrames
        mod=SleepCouplingFrames(info).cuda()
    elif method.startswith('event_bipolar'):
        from sleep_montage import BipolarSleepFrames
        mod=BipolarSleepFrames(info).cuda()
    else:mod=EventFrames(info).cuda()
    x=event_cache(base,mod)
    p=compact_array(base,info)
    y=np.load(base/'y.npy');g=np.load(base/'groups.npy')
    h=event_head(method,x.shape[1],x.shape[2],p.shape[1],len(info['label_values'])).cuda()
    sample=rng.choice(tr,min(700,len(tr)),replace=False)
    a=torch.as_tensor(x[sample],device='cuda').float()
    q=torch.as_tensor(p[sample],device='cuda').float()
    h.mu.copy_(a.mean((0,3),keepdim=True));h.inv.copy_(a.std((0,3),keepdim=True).clamp_min(.055).reciprocal())
    h.pm.copy_(q.mean(0));h.pi.copy_(q.std(0).clamp_min(.025).reciprocal())
    del a,q
    opt=torch.optim.AdamW(h.parameters(),lr=.0009,weight_decay=.045)
    w=sampling(y,g,tr,.6)
    rate,duration=scales(method)
    epochs=max(1,round((35 if 'long' in method else 20)*duration))
    for ep in range(epochs):
        for group in opt.param_groups:group['lr']=.0009*rate*(.15+.85*(1+math.cos(math.pi*ep/epochs))/2)
        rows=rng.choice(tr,min(len(tr),14000),replace=True,p=w)
        for i in range(0,len(rows),96):
            ix=rows[i:i+96];a=torch.as_tensor(x[ix],device='cuda').float();q=torch.as_tensor(p[ix],device='cuda')
            target=torch.as_tensor(y[ix],device='cuda')
            if 'mix' in method and rng.random()<.5:
                partner=torch.randperm(len(ix),device='cuda')
                lam=float(rng.beta(.5,.5))
                z=h(a*lam+a[partner]*(1-lam),q*lam+q[partner]*(1-lam))
                loss=lam*F.cross_entropy(z,target,label_smoothing=.04)+(1-lam)*F.cross_entropy(z,target[partner],label_smoothing=.04)
            else:loss=F.cross_entropy(h(a,q),target,label_smoothing=.05)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(),1.8);opt.step()
    kind='quality_events' if method.startswith('event_quality') else 'sleep_events'
    torch.save(dict(task=task,method=method,kind=kind,channels=x.shape[1],features=x.shape[2],public_dim=p.shape[1],state=h.cpu().state_dict()),dest/'model.pt')
    if not len(va):return None
    h.cuda().eval()
    with torch.inference_mode():return torch.cat([h(torch.as_tensor(x[ix],device='cuda'),torch.as_tensor(p[ix],device='cuda')).cpu()
                                                   for ix in np.array_split(va,(len(va)+63)//64)]).numpy()


def event_head(method, channels, features, public_dim, classes):
    if '_wave_' in method:
        from sleep_cascade import CascadeHead
        return CascadeHead(channels,features,public_dim,classes,method.rsplit('_wave_',1)[1])
    return EventHead(channels,features,public_dim,classes)
