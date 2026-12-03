"""One SSVEP scorer over fitted harmonic spatial responses and a public CBraMod embedding."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from latency_response import LatencyDescriptors
from task_response import TargetDescriptors
from steady import global_summary


class HarmonicTemplates(nn.Module):
    def __init__(self,info):
        super().__init__()
        self.length=info['input_shapes'][0][1]
        self.fs=info['sampling_rate_hz']
        self.k=len(info['label_values'])
        channel=[i for i,n in enumerate(info['channel_names']) if n.upper().startswith(('O','P','CP','TP'))]
        self.register_buffer('channel',torch.tensor(channel))
        self.register_buffer('hz',torch.zeros(self.k))
        self.register_buffer('white',torch.eye(len(channel)))
        self.register_buffer('templates',torch.zeros(3,self.k,5,len(channel),2))
        self.register_buffer('osc',torch.zeros(3,self.k,5,self.length,2))
        self.register_buffer('reliability',torch.ones(3,self.k,5))
        self.register_buffer('near',torch.arange(self.k).repeat(4,1).T.contiguous())

    def signals(self,x,m):
        x=torch.nan_to_num(x[:,self.channel].float()).clamp(-1e5,1e5)
        x=x-x.mean(-1,keepdim=True)
        x=x/x.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-3)
        return x.clamp(-8,8)*m[:,self.channel,None]

    @torch.no_grad()
    def fit(self,raw,mask,y,groups,rows,seed):
        device=self.hz.device
        subjects=np.unique(groups[rows])
        avgs=[];cov=[];counts=[]
        for person in subjects:
            keep=rows[groups[rows]==person]
            waves=torch.zeros(self.k,len(self.channel),self.length,device=device)
            n=torch.zeros(self.k,device=device)
            mat=torch.zeros_like(self.white)
            for ix in np.array_split(keep,(len(keep)+63)//64):
                lab=torch.as_tensor(y[ix],device=device);x=self.signals(torch.as_tensor(raw[ix],device=device),torch.as_tensor(mask[ix],device=device))
                waves.index_add_(0,lab,x);n+=torch.bincount(lab,minlength=self.k)
                mat+=(x@x.mT).sum(0)
            avgs.append(waves/n.clamp_min(1)[:,None,None])
            counts.append(n>0)
            cov.append(mat/(len(keep)*self.length))
        S=torch.stack(avgs)
        valid=torch.stack(counts)
        cov=torch.stack(cov).mean(0)
        e,v=torch.linalg.eigh(.78*cov+.22*torch.eye(len(cov),device=device)*cov.trace().clamp_min(.01)/len(cov))
        self.white.copy_((v*e.clamp_min(.02).rsqrt())@v.T)
        S=self.white@S
        pop=S.sum(0)/valid.sum(0).clamp_min(1)[:,None,None]
        t=torch.arange(self.length,device=device)/self.fs
        candidate=torch.linspace(6.,18.,241,device=device)
        harm=torch.arange(1,6,device=device)
        def phase(freq):
            a=-2*math.pi*freq[:,None,None]*harm[None,:,None]*t
            return torch.polar(torch.ones_like(a),a)
        w=torch.hann_window(self.length,device=device)
        A=phase(candidate)*w
        mag=(pop.to(torch.complex64)@A.reshape(-1,self.length).T).abs().square().mean(1)
        mag=mag.reshape(self.k,len(candidate),5)
        merit=(mag/mag.mean(1,keepdim=True).clamp_min(.0001)).clamp_max(18)
        merits=(merit*torch.tensor([1.,1.,.9,.65,.5],device=device)).sum(-1)
        self.hz.copy_(candidate[merits.argmax(1)])
        self.near.copy_(torch.cdist(self.hz[:,None],self.hz[:,None]).argsort(-1)[:,1:5])
        u=torch.linspace(0,1,self.length,device=device)
        windows=torch.stack([.45+.55*w,torch.sigmoid((u-.18)*20),torch.sigmoid((u-.43)*20)])
        osc=phase(self.hz)[None]*windows[:,None,None,:]/windows.sum(-1)[:,None,None,None]
        self.osc.copy_(torch.view_as_real(osc.contiguous()))
        coeff=torch.einsum('nkct,wkht->nwkhc',S.to(torch.complex64),osc)
        mean=coeff.sum(0)/valid.sum(0).clamp_min(1)[None,:,None,None]
        power=coeff.abs().square().sum((0,4))/valid.sum(0).clamp_min(1)[None,:,None]
        quality=(mean.abs().square().sum(-1)/power.clamp_min(1e-7)).clamp(0,1)
        self.reliability.copy_(quality)
        self.templates.copy_(torch.view_as_real(mean.contiguous()))
        return self

    def forward(self,x,m):
        a=(self.white @ self.signals(x,m)).to(torch.complex64)
        coeff=torch.einsum('bct,wkht->bwkhc',a,torch.view_as_complex(self.osc.contiguous()))
        template=torch.view_as_complex(self.templates.contiguous())
        energy=coeff.abs().square().sum(-1)
        norm=energy.sqrt()*template.abs().square().sum(-1).sqrt()
        match=(coeff*template.conj()).sum(-1)/norm.clamp_min(1e-6)
        local=energy.log1p()
        rel=(local-local.mean(2,keepdim=True))/local.std(2,unbiased=False,keepdim=True).clamp_min(.05)
        parts=[match.real,match.imag,match.abs(),rel,self.reliability.expand_as(rel)*match.real]
        step=torch.linspace(-.045,.045,11,device=x.device)
        theta=2*math.pi*self.hz[:,None,None]*torch.arange(1,6,device=x.device)[None,:,None]*step
        ph=torch.polar(torch.ones_like(theta),theta)
        score=(match[...,None]*ph).real*(.25+self.reliability[...,None])
        align=score.mean(-2)
        vector=torch.cat([piece.permute(0,2,1,3).flatten(2) for piece in parts],-1)
        return torch.cat((vector,align.permute(0,2,1,3).flatten(2)),dim=-1)


class CombinedTemplates(nn.Module):
    def __init__(self,info,method):
        super().__init__()
        base=TargetDescriptors if info['dataset']=='ssvep_02' or 'target' in method else LatencyDescriptors
        self.existing=base(info)
        self.likelihood = None
        if any(key in method for key in ("harmgauss", "jointgauss")):
            from harmonic_likelihood import HarmonicLikelihood
            self.likelihood = HarmonicLikelihood(info)
        self.discriminant='tdca' in method
        if self.discriminant:
            from tdca import TaskDiscriminant
            self.harm=TaskDiscriminant(info,method)
        else:self.harm=HarmonicTemplates(info)

    def fit(self,x,m,y,rows,device,g,seed):
        self.existing.fit(x,m,y,rows,device,g)
        if self.discriminant:self.harm.fit_source(self.existing,x,m,y,g,rows)
        else:self.harm.fit(x,m,y,g,rows,seed)
        if self.likelihood is not None:
            self.likelihood.fit(self.existing, x, m, y, g, rows)
        return self

    def forward(self,x,m):
        features=(self.harm.descriptors(self.existing.population,x,m) if self.discriminant else self.harm(x,m))
        if self.likelihood is not None:
            features = torch.cat((features, self.likelihood(self.existing.population, x, m)), dim=-1)
        return torch.cat((self.existing(x,m),features),dim=-1)


class ResponseClassifier(nn.Module):
    def __init__(self,dim,classes,method):
        super().__init__()
        self.register_buffer('mu',torch.zeros(dim));self.register_buffer('inv',torch.ones(dim))
        self.register_buffer('center',torch.zeros(400));self.register_buffer('pubinv',torch.ones(400))
        self.pub=nn.Sequential(nn.Linear(400,48),nn.LayerNorm(48),nn.GELU(),nn.Dropout(.2))
        self.cond=nn.Linear(48,dim)
        self.bias=nn.Linear(48,classes*4)
        self.encoder=nn.Sequential(nn.Dropout(.12),nn.Linear(dim*2+4,64),nn.LayerNorm(64),nn.GELU())
        self.competitors='competitor' in method
        self.context=self.competitors or 'context' in method or 'target' in method
        if self.competitors:
            self.query=nn.Linear(64,24,bias=False)
            self.key=nn.Linear(64,24,bias=False)
            self.near_bias=nn.Parameter(torch.tensor(1.))
            self.source_affinity=nn.Parameter(torch.zeros(classes,classes))
        self.final=nn.Sequential(nn.Dropout(.16),nn.Linear(128 if self.context else 64,1))
        self.k=classes
        self.cross_window_classes = any(key in method for key in ("paircontext", "jointgauss"))
        if self.cross_window_classes:
            self.rival_evidence = nn.Linear(64, 8, bias=False)
            self.confusion = nn.Parameter(torch.zeros(classes, classes, 8))
            self.rival_gate = nn.Linear(64, 8)
        self.class_spread = "classspread" in method

    def forward(self,feat,pub,near):
        pub=self.pub(((pub-self.center)*self.pubinv).clamp(-7,7))
        local=((feat-self.mu)*self.inv).clamp(-9,9)
        local=local*(1+.22*self.cond(pub).tanh()[:,None])
        relative=(local-local.mean(1,keepdim=True))/local.std(1,unbiased=False,keepdim=True).clamp_min(.25)
        h=self.encoder(torch.cat((local,relative.clamp(-8,8),self.bias(pub).reshape(len(pub),self.k,4)),-1))
        if self.cross_window_classes:
            # Each response to a distractor target may help discriminate another target.
            basis = self.rival_evidence(h).tanh()
            basis = basis - basis.mean(1, keepdim=True)
            pattern = torch.einsum("bje,kje->bke", basis, self.confusion) / math.sqrt(self.k)
            correction = (pattern * self.rival_gate(h).sigmoid()).sum(-1)
        if self.competitors:
            # A single scorer compares each class with likely alternatives for the same EEG window.
            sim=self.query(h)@self.key(h).mT/math.sqrt(24)
            neighbors=torch.zeros_like(self.source_affinity).scatter_(1,near,1.)
            sim=sim+self.source_affinity+self.near_bias*neighbors
            eye=torch.eye(self.k,device=h.device,dtype=torch.bool)
            rivals=sim.masked_fill(eye,-torch.inf).softmax(-1)@h
            h=torch.cat((h,h-rivals),dim=-1)
        elif self.context:h=torch.cat((h,h-h[:,near].mean(2)),dim=-1)
        score = self.final(h).squeeze(-1)
        return score + correction if self.cross_window_classes else score


def fit_response(task,method,base,info,tr,va,seed,dest):
    from splits import split_groups
    from recipes import scales
    rate_factor,time_factor=scales(method)
    torch.manual_seed(seed)
    raw=np.load(base/'x.npy',mmap_mode='r');m=np.load(base/'mask.npy',mmap_mode='r')
    y=np.load(base/'y.npy');g=np.load(base/'groups.npy')
    other_backbone=method.startswith(('st_harm','reve_harm'))
    if other_backbone:
        from sequence import STEncoder,ReveFeatures,cached_embeddings
        from splits import ROOT
        encoder=(ReveFeatures if method.startswith('reve_') else STEncoder)(info,ROOT/'assets').cuda()
        public=cached_embeddings(task,encoder,raw,m,base)
        del encoder
    else:public=np.load(base/'foundation.npy',mmap_mode='r')
    def prototype(rows):return CombinedTemplates(info,method).cuda().fit(raw,m,y,rows,'cuda',g,seed)
    def feature(mod,rows):
        with torch.inference_mode():
            return torch.cat([mod(torch.as_tensor(raw[ix],device='cuda'),torch.as_tensor(m[ix],device='cuda')).cpu() for ix in np.array_split(rows,(len(rows)+23)//24)])
    def embedding(rows):
        if other_backbone:
            vec=torch.as_tensor(public[rows].astype('float32'),device='cuda')
            return F.adaptive_avg_pool1d(vec[:,None,:],400).squeeze(1)
        return torch.cat([global_summary(torch.as_tensor(public[ix].astype('float32'),device='cuda'),info)
                          for ix in np.array_split(rows,(len(rows)+255)//256)])
    parts=[];labels=[];emb=[];neighbors=[]
    for h in split_groups(y,g,tr,3):
        train=np.setdiff1d(tr,h)
        assert not np.intersect1d(g[h],g[train]).size
        proto=prototype(train)
        parts.append(feature(proto,h));labels.append(y[h]);emb.append(embedding(h));neighbors.append(proto.harm.near.cpu())
    proto=prototype(tr)
    # Each window used to fit the classifier retains the neighbour order from its source-only prototype.
    ix_fold=np.concatenate([np.full(len(a),i) for i,a in enumerate(labels)])
    x=torch.cat(parts).cuda();label=torch.as_tensor(np.concatenate(labels),device='cuda')
    p=torch.cat(emb);k=len(info['label_values'])
    head=ResponseClassifier(x.shape[-1],k,method).cuda()
    head.mu.copy_(x.mean((0,1)));head.inv.copy_(x.std((0,1)).clamp_min(.015).reciprocal())
    head.center.copy_(p.mean(0));head.pubinv.copy_(p.std(0).clamp_min(.05).reciprocal())
    if head.class_spread:
        with torch.no_grad():
            correct = ((x[torch.arange(len(x), device=x.device),label] - head.mu)*head.inv).clamp(-7,7)
            spread = torch.stack([correct[label==k0].var(0,unbiased=False).mean().sqrt() for k0 in range(k)])
            margin = .65 * (spread/spread.mean()).square().clamp(.4,2.5)
    opt=torch.optim.AdamW(head.parameters(),lr=.0013,weight_decay=.028)
    epochs=(10 if task=='ssvep_01' else 15) if 'long' in method else (4 if task=='ssvep_01' else 9)
    epochs=max(1,round(epochs*time_factor))
    for epoch in range(epochs):
        head.train()
        for pg in opt.param_groups:pg['lr']=rate_factor*.0014/(1+.12*epoch)
        batches=[]
        for fi in range(len(parts)):
            members=torch.tensor(np.flatnonzero(ix_fold==fi),device='cuda')
            members=members[torch.randperm(len(members),device='cuda')]
            batches.extend((fi,idx) for idx in members.split(128))
        perm=torch.randperm(len(batches)).tolist()
        for bi in perm:
            f,r=batches[bi];z=head(x[r],p[r],neighbors[f].to('cuda'))
            if head.class_spread:
                z = z - F.one_hot(label[r],k) * margin[None]
            loss=F.cross_entropy(z,label[r],label_smoothing=.045)
            if 'margin' in method:
                truth=label[r]
                positive=z.gather(1,truth[:,None])
                negatives=z.masked_fill(F.one_hot(truth,k).bool(),-torch.inf).topk(4,dim=1).values
                loss=loss+.16*F.softplus(negatives-positive+.3).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    torch.save(dict(kind='harmonic_response',method=method,task=task,dim=x.shape[-1],proto=proto.cpu().state_dict(),head=head.cpu().state_dict()),dest/'model.pt')
    if not len(va):return None
    proto.cuda().eval();head.cuda().eval()
    v=feature(proto,va).cuda();q=embedding(va)
    with torch.inference_mode():
        return torch.cat([head(v[i:i+128],q[i:i+128],proto.harm.near).cpu() for i in range(0,len(v),128)]).numpy()
