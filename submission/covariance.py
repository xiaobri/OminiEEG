"""Filter-bank tangent-space features and source-domain discrepancy for single-window decoding."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from steady import global_summary


class Covariances(nn.Module):
    def __init__(self,info,method):
        super().__init__()
        self.method=method
        self.fs=info["sampling_rate_hz"]
        c,n=info['input_shapes'][0]
        names=[v.upper().strip('.').replace('EEG ','') for v in info['channel_names']]
        picks=list(range(c))
        if info['dataset'].startswith('motor'):
            near=[i for i,name in enumerate(names) if name.startswith(('FC','C','P'))]
            if len(near)>=8:picks=near
        idx=np.array(picks)[np.round(np.linspace(0,len(picks)-1,min(22,len(picks)))).astype(int)]
        self.register_buffer('channel',torch.tensor(idx))
        self.length=n;self.k=len(info['label_values'])
        freq=torch.fft.rfftfreq(n,1/info['sampling_rate_hz'])
        spec=[(1.,4.),(4.,8.),(8.,12.),(12.,16.),(16.,23.),(23.,32.),(32.,47.)]
        self.register_buffer('filters',torch.stack([torch.sigmoid((freq-a)*1.6)*torch.sigmoid((b-freq)*1.6) for a,b in spec]))
        self.n=len(idx);self.segments=3
        b=len(spec);eye=torch.eye(self.n)
        self.register_buffer('whiten',eye.repeat(self.segments,b,1,1))
        self.register_buffer('filters_csp',torch.zeros(self.segments,b,self.k,min(4,self.n),self.n))
        self.register_buffer('basis',torch.eye(self.n).repeat(self.segments,b,1,1))
        r,c=torch.triu_indices(self.n,self.n)
        self.register_buffer('r',r);self.register_buffer('c',c)

    def rawcov(self,raw,mask):
        x=torch.nan_to_num(raw[:,self.channel].float()).clamp(-1e5,1e5)
        m=mask[:,self.channel].float()
        x=(x-x.mean(-1,keepdim=True))*m[...,None]
        if self.n>=8 and 'unref' not in self.method:
            x=(x-.65*(x.sum(1,keepdim=True)/m.sum(-1).clamp_min(1)[:,None,None]))*m[...,None]
        spectrum=torch.fft.rfft(x)
        bank=torch.fft.irfft(spectrum[:,None]*self.filters[None,:,None,:],n=self.length)
        cov=[]
        for start,end in [(0,self.length),(0,max(2,self.length*3//5)),(self.length*2//5,self.length)]:
            w=bank[...,start:end]
            w=w-w.mean(-1,keepdim=True)
            c=w @ w.mT/max(end-start-1,1)
            if any(name in self.method for name in ("shrinkonly","multisine","sineshrink")):
                from spectral_estimation import tapered_covariance, shrink_covariance
                if "sine" in self.method:
                    segment=x[...,start:end]
                    c=tapered_covariance(segment-segment.mean(-1,keepdim=True),self.fs)
                if "shrink" in self.method:
                    c=shrink_covariance(c,m,end-start,self.fs)
            cov.append(c)
        return torch.stack(cov,1)

    @torch.no_grad()
    def fit(self,raw,mask,labels,groups,tr,seed):
        device=self.whiten.device;rng=np.random.default_rng(seed)
        class_cov=torch.zeros(self.k,*self.whiten.shape,device=device,dtype=torch.float64)
        count_class=torch.zeros(self.k,device=device)
        for subject in np.unique(groups[tr]):
            source=tr[groups[tr]==subject]
            for label in np.unique(labels[source]):
                ix=source[labels[source]==label]
                ix=rng.choice(ix,min(len(ix),72),replace=False)
                total=torch.zeros_like(self.whiten,dtype=torch.float64)
                for batch in np.array_split(ix,(len(ix)+23)//24):
                    C=self.rawcov(torch.as_tensor(raw[batch],device=device),torch.as_tensor(mask[batch],device=device))
                    trace=C.diagonal(dim1=-1,dim2=-2).mean(-1).clamp_min(1e-7)
                    C=C/trace[...,None,None]
                    total+=C.double().sum(0)
                class_cov[label]+=total/len(ix);count_class[label]+=1
        class_cov/=count_class.clamp_min(1)[:,None,None,None,None]
        pooled=class_cov.mean(0)
        eye=torch.eye(self.n,device=device,dtype=torch.float64)
        shrunk=.78*pooled+.22*eye
        v,u=torch.linalg.eigh(shrunk)
        self.whiten.copy_((u*v.clamp_min(.005).rsqrt().unsqueeze(-2))@u.mT)
        self.basis.copy_(u.flip(-1))
        w=self.whiten.double()
        for label in range(self.k):
            contrast=w@(class_cov[label]-pooled)@w.mT
            v,u=torch.linalg.eigh(contrast)
            idx=v.abs().argsort(-1,descending=True)[...,:self.filters_csp.shape[-2]]
            u=u.gather(-1,idx.unsqueeze(-2).expand(*u.shape[:-1],idx.size(-1)))
            self.filters_csp[:,:,label].copy_(u.mT@w)
        return self

    def forward(self,raw,mask):
        C=self.rawcov(raw,mask)
        d=C.diagonal(dim1=-2,dim2=-1).clamp_min(1e-7)
        scaled=C/d.mean(-1).clamp_min(1e-7)[...,None,None]
        sp=self.filters_csp
        variation=((sp @ scaled.unsqueeze(3))*sp).sum(-1).clamp_min(.0001).log()
        corr=C*(d.rsqrt().unsqueeze(-1)*d.rsqrt().unsqueeze(-2))
        W=self.whiten
        glob=W @ scaled @ W.mT
        eye=torch.eye(self.n,device=C.device)
        def tangent(m):
            eig,vec=torch.linalg.eigh(.7*m+.3*eye)
            return (vec*eig.clamp_min(.01).log().unsqueeze(-2))@vec.mT
        lt=tangent(glob);lc=tangent(corr)
        a=lt[...,self.r,self.c];b=lc[...,self.r,self.c]
        return torch.cat((a.flatten(1),b.flatten(1),d.log().flatten(1),variation.flatten(1)),-1)


class CorrelationClassifier(nn.Module):
    def __init__(self,dim,classes,method):
        super().__init__()
        self.method=method
        self.register_buffer('center',torch.zeros(dim))
        self.register_buffer('inv',torch.ones(dim))
        self.register_buffer('pub_center',torch.zeros(400))
        self.register_buffer('pub_inv',torch.ones(400))
        self.local=nn.Sequential(nn.Dropout(.25),nn.Linear(dim,96),nn.LayerNorm(96),nn.GELU())
        self.public=nn.Sequential(nn.Dropout(.18),nn.Linear(400,48),nn.LayerNorm(48),nn.GELU())
        self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(144,classes))
        self.linear=nn.Linear(dim,classes,bias=False)

    def forward(self,x,p):
        x=((x-self.center)*self.inv).clamp(-6,6)
        p=((p-self.pub_center)*self.pub_inv).clamp(-6,6)
        h=torch.cat((self.local(x),self.public(p)),1)
        return self.head(h)+.15*self.linear(x),h


def fit_cov(task,method,base,info,tr,va,seed,dest):
    from methods import sampling
    from recipes import scales
    rate_factor,time_factor=scales(method)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    raw=np.load(base/'x.npy',mmap_mode='r');mask=np.load(base/'mask.npy',mmap_mode='r')
    labels=np.load(base/'y.npy');groups=np.load(base/'groups.npy')
    pub=np.load(base/'foundation.npy',mmap_mode='r');k=len(info['label_values'])
    mod=Covariances(info,method).cuda().fit(raw,mask,labels,groups,tr,seed)
    def encode(ids):
        first=[];second=[]
        with torch.no_grad():
            for batch in np.array_split(ids,(len(ids)+31)//32):
                z=mod(torch.as_tensor(raw[batch],device='cuda'),torch.as_tensor(mask[batch],device='cuda'))
                first.append(z.half().cpu())
                second.append(global_summary(torch.as_tensor(pub[batch].astype('float32'),device='cuda'),info).half().cpu())
        return torch.cat(first),torch.cat(second)
    x,p=encode(tr)
    # Large matrices stay in pinned host memory; training only transfers the sampled rows.
    head=CorrelationClassifier(x.shape[-1],k,method).cuda()
    sample=rng.choice(len(tr),min(2200,len(tr)),replace=False)
    h=x[sample].float().cuda();q=p[sample].float().cuda()
    head.center.copy_(h.mean(0));head.inv.copy_(h.std(0).clamp_min(.08).reciprocal())
    head.pub_center.copy_(q.mean(0));head.pub_inv.copy_(q.std(0).clamp_min(.06).reciprocal())
    del h,q
    weight=sampling(labels,groups,tr,.72)
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.08)
    epochs=max(1,round((25 if 'long' in method else 13)*time_factor))
    directions=F.normalize(torch.randn(144,16,device='cuda'),dim=0)
    for ep in range(epochs):
        head.train()
        for pg in opt.param_groups:pg['lr']=rate_factor*.0009*(.2+.8*(1+math.cos(math.pi*ep/epochs))*.5)
        idx=rng.choice(len(tr),min(len(tr),8000),replace=True,p=weight)
        for arr in np.array_split(idx,(len(idx)+127)//128):
            features=x[arr].cuda().float();public=p[arr].cuda().float()
            y=torch.tensor(labels[tr[arr]],device='cuda')
            z,latent=head(features,public)
            loss=F.cross_entropy(z,y,label_smoothing=.08)
            if 'sw' in method:
                # Compare random one-dimensional projections of source subpopulations within each class.
                people=groups[tr[arr]]
                unique=rng.permutation(np.unique(people))
                left=torch.as_tensor(np.isin(people,unique[:len(unique)//2]),device='cuda')
                proj=latent@directions
                penalties=[]
                for label in range(k):
                    a=proj[left & (y==label)];b=proj[(~left)&(y==label)]
                    size=min(len(a),len(b))
                    if size>=3:
                        av=a[:size].sort(0).values;bv=b[:size].sort(0).values
                        penalties.append((av-bv).square().mean())
                if penalties:loss=loss+.12*torch.stack(penalties).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),2.);opt.step()
    torch.save(dict(kind='correlation',task=task,method=method,dim=x.shape[-1],proto=mod.cpu().state_dict(),head=head.cpu().state_dict()),dest/'model.pt')
    if not len(va):return None
    mod.cuda();head.cuda().eval()
    v,q=encode(va)
    with torch.inference_mode():return torch.cat([head(v[i:i+128].cuda().float(),q[i:i+128].cuda().float())[0].cpu() for i in range(0,len(q),128)]).numpy()
