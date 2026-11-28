"""Inductive motor-imagery normalization and training-only source-estimated reflection symmetry."""
import re
import numpy as np
import torch
from torch import nn


class MotorFrame(nn.Module):
    def __init__(self,info,method=''):
        super().__init__()
        c,n=info['input_shapes'][0]
        hz=torch.fft.rfftfreq(n,1/info['sampling_rate_hz'])
        # The motor alpha and beta bands explicitly do not enter this nuisance covariance estimate.
        self.register_buffer('background',(((hz>=2)&(hz<6))|((hz>=34)&(hz<48))|((hz>52)&(hz<80))).float())
        self.register_buffer('eye',torch.eye(c))
        self.power=-.20 if 'mild' in method else (-.50 if 'strong' in method else -.35)
        self.register_buffer('hemisphere',None)
        if 'ipsilateral' in method:
            sides=[]
            for name in info['channel_names']:
                suffix=re.search(r'(\d+)$',name.strip().upper())
                sides.append(0 if suffix is None else (1 if int(suffix.group(1))%2 else -1))
            side=torch.tensor(sides)
            # Positive-semidefinite damping retains partial coupling between left and right hemispheres.
            self.hemisphere=.4+.6*(side[:,None]==side).float()

    def forward(self,x,mask):
        with torch.autocast(device_type=x.device.type,enabled=False):
            a=torch.nan_to_num(x.float(),nan=0.,posinf=0.,neginf=0.).clamp(-1e5,1e5)*mask[:,:,None]
            a=a-a.mean(-1,keepdim=True)
            background=torch.fft.irfft(torch.fft.rfft(a)*self.background,n=a.shape[-1])
            cov=(background@background.mT)/a.shape[-1]
            if self.hemisphere is not None:cov=cov*self.hemisphere
            level=cov.diagonal(dim1=-2,dim2=-1).sum(-1)/mask.sum(-1).clamp_min(1)
            cov=cov/level.clamp_min(1e-6)[:,None,None]
            eig,basis=torch.linalg.eigh(.55*cov+.45*self.eye)
            transform=(basis*eig.clamp(.25,6.).pow(self.power).unsqueeze(-2))@basis.mT
            return (transform@a)*mask[:,:,None]


def reflection(info,raw,m,y,g,tr,device):
    from scipy.optimize import linear_sum_assignment
    names=[re.sub(r'[^A-Z0-9]','',name.upper().replace('EEG','').split('-')[0]) for name in info['channel_names']]
    mapping=[]
    for i,name in enumerate(names):
        match=re.fullmatch(r'([A-Z]+)([1-9][0-9]*)',name)
        other=name
        if match:
            n=int(match.group(2))
            other=match.group(1)+str(n+1 if n%2 else n-1)
        mapping.append(names.index(other) if other in names else i)
    mapping=np.array(mapping)
    if not np.array_equal(mapping[mapping],np.arange(len(mapping))):raise ValueError('Incomplete reflection pairs')
    hz=torch.fft.rfftfreq(raw.shape[-1],1/info['sampling_rate_hz']).to(device)
    filters=torch.stack([((hz>=a)&(hz<b)).float() for a,b in [(7,11),(10,15),(15,22),(22,30)]])
    filters=filters/filters.sum(-1,keepdim=True).clamp_min(1)
    k=len(info['label_values'])
    persons=[]
    for subject in np.unique(g[tr]):
        ids=tr[g[tr]==subject]
        if len(np.unique(y[ids]))<k:continue
        moments=torch.zeros(k,len(names),len(filters),device=device)
        counts=torch.zeros(k,device=device)
        for at in range(0,len(ids),64):
            ix=ids[at:at+64]
            sig=torch.as_tensor(raw[ix],device=device).float()*torch.as_tensor(m[ix],device=device)[:,:,None]
            powr=torch.fft.rfft(sig-sig.mean(-1,keepdim=True)).abs().square()
            loc=(powr@filters.T).clamp_min(.001).log()
            label=torch.as_tensor(y[ix],device=device)
            moments.index_add_(0,label,loc)
            counts+=torch.bincount(label,minlength=k)
        vals=moments/counts[:,None,None]
        vals=vals-vals.mean(0,keepdim=True)
        persons.append((vals/vals.square().mean().clamp_min(.0001).sqrt()).cpu().numpy())
    identity=np.arange(k)
    if len(persons)<3 or np.sum(mapping!=np.arange(len(names)))<4:return mapping,identity,False
    mats=np.stack(persons)
    def assignment(data):
        avg=data.mean(0)
        flat=avg.reshape(k,-1)
        reflected=avg[:,mapping].reshape(k,-1)
        cost=np.square(reflected[:,None,:]-flat[None,:,:]).mean(-1)
        return linear_sum_assignment(cost)[1]
    target=assignment(mats)
    if not np.array_equal(target[target],identity):return mapping,identity,False
    # Uncertain label flips are rejected using leave-one-source-participant fits only.
    stable=sum(np.array_equal(target,assignment(np.delete(mats,i,axis=0))) for i in range(len(mats)))
    return mapping,target,stable>=.7*len(mats)
