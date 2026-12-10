"""Source-domain robustness ablations retaining the v5.1 public-backbone architectures."""
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from foundation import Foundation
from montage import Montage
from motor_aligned import AlignedMotor
from neural import EEGAdapter, compact_public
from spectrogram import Spectrogram, SpectrumHead


def cross_subject_contrast(features, targets, subjects, temperature=.2):
    """Match the same source class across different people within one training minibatch."""
    unit = F.normalize(features.float(), dim=1)
    scores = unit @ unit.T / temperature
    other_person = subjects[:, None] != subjects[None, :]
    partners = other_person & (targets[:, None] == targets[None, :])
    counts = partners.sum(1)
    log_normalizer = torch.logsumexp(scores.masked_fill(~other_person, -1e4), dim=1)
    positive_score = (scores * partners).sum(1) / counts.clamp_min(1)
    valid = counts > 0
    return ((log_normalizer - positive_score) * valid).sum() / valid.sum().clamp_min(1)


class DomainModel(nn.Module):
    def __init__(self,info,assets,ck):
        super().__init__()
        self.info=info;self.base=ck['base']
        self.frame=None
        if 'mi_white' in ck['method']:
            from motor_frame import MotorFrame
            self.frame=MotorFrame(info,ck['method'])
        file=Path(assets)/'cbramod-pretrained.pth'
        if self.base in ('montage','motor_aligned'):
            self.head=(Montage if self.base=='montage' else AlignedMotor)(info,file)
            state=self.head.state_dict()
            if set(ck['delta'])!=set(self.head.delta()):raise ValueError('Invalid domain-adapted checkpoint')
            state.update(ck['delta']);self.head.load_state_dict(state)
        else:
            self.back=Foundation(info,file)
            if self.base=='neural':self.head=EEGAdapter(info,ck['dim'])
            elif self.base=='spectrum':
                self.extract=Spectrogram(info);self.head=SpectrumHead(info,ck['dim'],ck['bands'])
            else:raise ValueError(self.base)
            self.head.load_state_dict(ck['state'])

    def forward(self,x,m):
        if self.frame is not None:x=self.frame(x,m)
        if self.base in ('montage','motor_aligned'):return self.head(x.float(),m).float()
        p=compact_public(self.back(x,m).half().float(),self.info)
        if self.base=='spectrum':return self.head(self.extract(x,m).half(),p)
        return self.head(x,m,p)


def fit_domain(task,method,base,info,tr,va,seed,dest):
    from methods import sampling
    from recipes import scales
    from splits import ROOT
    from train_neural import compact_array
    from train_spectrum import spectra
    import predict
    package=Path(predict.__file__).resolve().parent
    # In the final bundle the architecture exposed to the evaluator is research/<recipe>.
    cfg=json.loads((package/'training/train_config.yaml').read_text())['tasks'][task]
    base_kind=cfg.get('reference_architecture',cfg['architecture'])
    if base_kind=='geometry':base_kind='neural'
    if base_kind not in ('neural','spectrum','montage','motor_aligned'):raise ValueError(task)
    augment_spectrum=method.startswith(('domain_fourier','domain_common'))
    if augment_spectrum:
        if base_kind not in ('montage','motor_aligned'):
            raise ValueError('Source waveform perturbations require an end-to-end waveform model')
        from source_spectrum import perturb_source
    epochs=cfg.get('reference_epochs',cfg.get('epochs',12))
    if task=='disease_01':epochs=12
    if 'long' in method:epochs=max(6,round(epochs*1.5))
    if 'short' in method:epochs=max(3,round(epochs*.7))
    rate_factor,time_factor=scales(method)
    epochs=max(1,round(epochs*time_factor))
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    raw=np.load(base/'x.npy',mmap_mode='r');mask=np.load(base/'mask.npy',mmap_mode='r')
    y=np.load(base/'y.npy');g=np.load(base/'groups.npy')
    original=raw
    frame=None;mirror=None
    if 'mi_white' in method:
        from motor_frame import MotorFrame
        frame=MotorFrame(info,method).to('cpu')
        transformed=np.empty((len(tr),*raw.shape[1:]),dtype='float32')
        with torch.no_grad():
            for j in range(0,len(tr),24):
                ix=tr[j:j+24]
                transformed[j:j+len(ix)]=frame(torch.as_tensor(raw[ix],device='cpu'),torch.as_tensor(mask[ix],device='cpu')).cpu().numpy()
        class SourceWindows:
            shape=raw.shape
            def __getitem__(self,ids):return transformed[np.searchsorted(tr,ids)]
        raw=SourceWindows()
    if 'mirror' in method:
        from motor_frame import reflection
        cols,permutation,reliable=reflection(info,original,mask,y,g,tr,'cpu')
        if reliable:mirror=(torch.as_tensor(cols,device='cpu'),torch.as_tensor(permutation,device='cpu'))
    labels=torch.tensor(y,device='cpu')
    x=pub=None;dim=bands=0
    if base_kind in ('montage','motor_aligned'):
        net=(Montage if base_kind=='montage' else AlignedMotor)(info,ROOT/'assets/cbramod-pretrained.pth').to('cpu')
        if hasattr(net,'fit_source'):net.fit_source(raw,mask,g,tr,'cpu')
        if 'spatialinit' in method:
            if base_kind!='montage':raise ValueError('Source spatial initialization requires a trainable montage')
            from source_montage import initialize_montage
            initialize_montage(net,info,original,mask,y,g,tr,seed,method)
        if base_kind=='montage':
            rates=[.0016,3e-5,4e-5,.0007]
            params=[[net.offset,net.gain],list(net.backbone.encoder.patch_embedding.parameters()),list(net.backbone.encoder.encoder.layers[-4:].parameters()),list(net.read.parameters())+list(net.head.parameters())]
            size=min(len(tr),7500);batch=32 if raw.shape[-1]>=1600 else 48
        else:
            rates=[5e-5,3e-4,8e-4]
            params=[list(net.backbone.encoder.patch_embedding.parameters()),list(net.adapters.parameters()),list(net.head.parameters())+list(net.read.parameters())]
            size=min(len(tr),4200);batch=24 if raw.shape[1]*raw.shape[-1]>30000 else 40
    else:
        pub=compact_array(base,info);dim=pub.shape[1]
        chosen=rng.choice(tr,min(1024,len(tr)),replace=False)
        if base_kind=='spectrum':
            x=spectra(base,info,'cpu');bands=x.shape[2]
            net=SpectrumHead(info,dim,bands).to('cpu')
            data=x[chosen].astype('float32')
            net.mean.copy_(torch.as_tensor(data.mean((0,3),keepdims=True)))
            net.scale.copy_(torch.as_tensor(1/np.maximum(.15,data.std((0,3),keepdims=True))))
            del data
        else:
            net=EEGAdapter(info,dim).to('cpu')
            data=raw[chosen][:,:,::max(1,raw.shape[-1]//120)]
            center=np.median(data,axis=(0,2));scale=1.4826*np.median(np.abs(data-center[None,:,None]),axis=(0,2))
            net.center.copy_(torch.tensor(center[None,:,None]));net.inv.copy_(torch.tensor(1/np.maximum(.01,scale)[None,:,None]))
        net.pm.copy_(torch.tensor(pub[chosen].mean(0)));net.ps.copy_(torch.tensor(1/np.maximum(.02,pub[chosen].std(0))))
        rates=[.0009];params=[list(net.parameters())];batch=80;size=min(len(tr),11000)
    opt=torch.optim.AdamW([dict(params=p,lr=r,base_rate=r*rate_factor) for p,r in zip(params,rates)],weight_decay=.03)
    motor_aug = None
    if method.endswith(('_segment','_freqshift')):
        from motor_augmentation import MotorAugmentation
        motor_aug = MotorAugmentation(method.rsplit('_',1)[-1], y, g, tr, info['sampling_rate_hz'])
    alpha=.55 if base_kind=='montage' else .6
    weights=sampling(y,g,tr,alpha)
    _,source_index=np.unique(g[tr],return_inverse=True)
    which=torch.tensor(source_index,device='cpu')
    group_losses=torch.ones(int(source_index.max())+1,device='cpu')
    paired=None
    if 'pairrank' in method:
        from within_person import WithinPersonPairs
        paired=WithinPersonPairs(source_index,y[tr],batch)
    bags='_bagsub' in method
    if bags:
        members=[np.flatnonzero(source_index==i) for i in range(len(group_losses))]
        identity_labels=[]
        for ids in members:
            values=np.unique(y[tr[ids]])
            if len(values)!=1:raise ValueError('Subject-grouped supervision needs a single target per training participant')
            identity_labels.append(values[0])
        by_label=[np.flatnonzero(np.asarray(identity_labels)==k) for k in range(len(info['label_values']))]
        if any(not len(ids) for ids in by_label):raise ValueError('Every source label needs a training participant')
    adversary=None
    if '_csa' in method and len(group_losses)>1:
        from source_adversary import SourceAdversary,center_order
        feature_array=np.load(base/'foundation.npy',mmap_mode='r')
        curriculum=center_order(feature_array,tr,source_index)
        output=(net.classify if base_kind=='neural' else net.head)[-1]
        adversary=SourceAdversary(output,len(group_losses)).to('cpu')
        opt.add_param_group(dict(params=adversary.parameters(),lr=.001,base_rate=.001*rate_factor))
    rdrop=('rdrop' in method or 'joint' in method)
    dro=('dro_' in method and 'rdrop_' not in method) or 'joint' in method
    mix=('style' in method or 'joint' in method)
    sharp='sam' in method
    align='align_sam' in method
    saved_features = []
    contrast_hook = None
    if 'subcontrast' in method:
        classifier = net.classify if base_kind == 'neural' else net.head
        def capture_features(layer, inputs):
            saved_features[:] = [inputs[0]]
        contrast_hook = classifier[-1].register_forward_pre_hook(capture_features)
    def inputs(ids,augment=False):
        m=torch.as_tensor(mask[ids],device='cpu')
        signal=torch.as_tensor((x if base_kind=='spectrum' else raw)[ids],device='cpu').float()
        p=torch.as_tensor(pub[ids],device='cpu') if pub is not None else None
        if augment and mix and len(ids)>2:
            donor=torch.randperm(len(ids),device='cpu')
            if base_kind=='spectrum':
                profile=signal.mean(-1,keepdim=True)
                signal=signal+.16*(profile[donor]-profile)
            else:
                power=signal.std(-1,keepdim=True).clamp_min(.02)
                gain=(power[donor]/power).clamp(.2,5).pow(.18)
                signal=signal*gain
        return signal,m,p
    def evaluate(batch_values):
        sig,m,p=batch_values
        if base_kind in ('montage','motor_aligned'):
            with torch.autocast('cpu',enabled=False):z=net(sig,m)
            return z.float()
        if base_kind=='neural':return net(sig,m,p)
        return net(sig,p)
    from trajectory import duration, finish_epoch
    epochs=duration(epochs)
    from epoch_state import restore, snapshot
    training = json.loads((dest/'run.json').read_text())['resume_identity']
    starting_epoch = restore(dest,net,opt,rng,math.ceil(size/batch),training)
    for ep in range(starting_epoch,epochs):
        net.train()
        if base_kind=='montage':
            for layer in net.backbone.encoder.encoder.layers[:-4]:layer.eval()
        if base_kind=='motor_aligned':net.backbone.encoder.encoder.eval()
        for pg in opt.param_groups:pg['lr']=pg['base_rate']*min(1,(ep+1)/2)*(.15+.85*(1+math.cos(math.pi*ep/epochs))*.5)
        effective=weights
        if adversary is not None:
            progress=min(1.,(ep+1)/max(1.,epochs*.55))
            n=min(len(curriculum),max(2,math.ceil(progress*len(curriculum))))
            active=np.isin(source_index,curriculum[:n])
            if len(np.unique(y[tr[active]]))==len(info['label_values']):
                effective=np.zeros(len(tr))
                effective[active]=sampling(y,g,tr[active],alpha)
        if paired is not None:
            grouped=paired.batches(rng,size)
        elif bags:
            per_class=max(1,batch//(8*len(by_label)))
            grouped=[]
            for _ in range(math.ceil(size/(per_class*len(by_label)*8))):
                people=np.concatenate([rng.choice(ids,per_class,replace=len(ids)<per_class) for ids in by_label])
                grouped.append(np.concatenate([rng.choice(members[person],8,replace=len(members[person])<8) for person in people]))
        else:
            rows=rng.choice(len(tr),size,replace=True,p=effective)
            grouped=np.array_split(rows,(len(rows)+batch-1)//batch)
        for offsets in grouped:
            ids=tr[offsets];targets=labels[ids];source=which[offsets]
            values=inputs(ids,True)
            if motor_aug is not None:
                sig,msk,p=values
                values=motor_aug(sig,msk,ids,raw,mask,rng),msk,p
            if augment_spectrum and rng.random()<.75:
                sig,msk,p=values
                values=perturb_source(sig,msk,targets,method),msk,p
            if mirror is not None:
                sig,msk,p=values
                probability=.20 if 'mirror_light' in method else (.50 if 'mirror_balanced' in method else .35)
                if 'mirror_gradual' in method:probability=.1+.35*min(1.,(ep+1)/max(1.,epochs*.5))
                side=torch.rand(len(ids),device='cpu')<probability
                cols,classes=mirror
                values=torch.where(side[:,None,None],sig[:,cols],sig),torch.where(side[:,None],msk[:,cols],msk),p
                targets=torch.where(side,classes[targets],targets)
            z=evaluate(values)
            losses=F.cross_entropy(z,targets,label_smoothing=.05,reduction='none')
            if dro:
                with torch.no_grad():
                    sums=torch.zeros_like(group_losses).scatter_add_(0,source,losses.detach())
                    num=torch.bincount(source,minlength=len(sums))
                    group_losses.copy_(torch.where(num>0,.93*group_losses+.07*sums/num.clamp_min(1),group_losses))
                w=(group_losses[source]-group_losses.mean()).mul(.9).exp().clamp(.35,2.8)
                loss=(losses*w).sum()/w.sum()
            else:loss=losses.mean()
            if contrast_hook is not None:
                strength = .05 if 'light' in method else .16
                loss = loss + strength * cross_subject_contrast(saved_features[0], targets, source)
            if paired is not None:
                loss=loss+.25*paired.loss(z,'center' in method)
            if bags:
                person_scores=z.view(-1,8,z.shape[-1]).mean(1)
                person_labels=targets.view(-1,8)[:,0]
                risk=F.cross_entropy(person_scores,person_labels,label_smoothing=.05,reduction='none')
                loss=.58*loss+.42*risk.mean()
                if 'rex' in method:
                    loss=loss+.12*risk.var(unbiased=False)
                if 'center' in method:
                    prob=person_scores.softmax(1).view(len(by_label),per_class,-1)
                    loss=loss+.16*prob.var(1,unbiased=False).mean()
            if rdrop:
                z2=evaluate(values)
                kl=(F.kl_div(z.log_softmax(-1),z2.softmax(-1),reduction='batchmean')+
                    F.kl_div(z2.log_softmax(-1),z.softmax(-1),reduction='batchmean'))*.5
                loss=.5*loss+.5*F.cross_entropy(z2,targets,label_smoothing=.05)+.25*kl
            if adversary is not None:
                strength=(.12 if 'soft' in method else .35)*min(1.,(ep+1)/max(1.,epochs*.4))
                loss=loss+.20*adversary(source,strength)
            opt.zero_grad(set_to_none=True);loss.backward()
            if sharp:
                params_grad=[p for p in net.parameters() if p.grad is not None]
                norm=torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params_grad])).clamp_min(1e-9)
                changes=[p.grad.detach()*(.025/norm) for p in params_grad]
                if align:
                    if 'group' in method:
                        source_people=np.unique(source_index)
                        take=rng.choice(source_people,max(1,len(source_people)//3),replace=False)
                        keep=np.isin(source_index,take)
                        auxiliary=weights*keep
                        auxiliary=auxiliary/auxiliary.sum()
                    else:auxiliary=weights
                    aux=rng.choice(tr,max(8,len(ids)//4),p=auxiliary,replace=True)
                    aux_loss=F.cross_entropy(evaluate(inputs(aux,True)),labels[aux],label_smoothing=.05)
                    grad=torch.autograd.grad(aux_loss,params_grad,allow_unused=True)
                    aux_norm=torch.linalg.vector_norm(torch.stack([v.detach().norm() for v in grad if v is not None])).clamp_min(1e-9)
                    radius=.05 if 'wide' in method else .025
                    changes=[radius*(2*p.grad.detach()/norm-(v.detach()/aux_norm if v is not None else 0.)) for p,v in zip(params_grad,grad)]
                with torch.no_grad():
                    for p,upd in zip(params_grad,changes):p.add_(upd)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(evaluate(values),targets,label_smoothing=.05).backward()
                with torch.no_grad():
                    for p,upd in zip(params_grad,changes):p.sub_(upd)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step()
        finish_epoch(net,ep+1,epochs)
        snapshot(dest,net,opt,rng,ep+1,training)
        if ep%5==4:print(task,method,ep+1,'/',epochs,flush=True)
    if adversary is not None:adversary.hook.remove()
    if contrast_hook is not None:
        contrast_hook.remove()
        saved_features.clear()
    ck=dict(task=task,method=method,kind='domain',base=base_kind,dim=dim,bands=bands)
    if base_kind in ('montage','motor_aligned'):ck['delta']=net.delta()
    else:ck['state']=net.cpu().state_dict()
    torch.save(ck,dest/'model.pt')
    if not len(va):return None
    model=DomainModel(info,ROOT/'assets',ck).to('cpu').eval()
    with torch.inference_mode():
        return torch.cat([model(torch.as_tensor(original[ix],device='cpu'),torch.as_tensor(mask[ix],device='cpu')).cpu() for ix in np.array_split(va,(len(va)+7)//8)]).numpy()
