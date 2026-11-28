"""Source-only training of one classifier per task. Public feature extraction is independent per window."""
from pathlib import Path
import hashlib
import math
import os
import fcntl
import json
import numpy as np
import torch
import torch.nn.functional as F

from pooling import TokenClassifier, WindowFeatures
from splits import ROOT


def features_for(task,base,extract):
    import pooling
    fingerprint=hashlib.sha256(Path(pooling.__file__).read_bytes()).hexdigest()[:16]
    folder=ROOT/'runs/research20/cache'/fingerprint/task
    folder.mkdir(parents=True,exist_ok=True)
    files=[folder/'tokens.npy',folder/'band.npy']
    with (folder/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not all(p.exists() for p in files):
            pub=np.load(base/'foundation.npy',mmap_mode='r')
            raw=np.load(base/'x.npy',mmap_mode='r')
            mask=np.load(base/'mask.npy',mmap_mode='r')
            shapes=[(len(pub),extract.token_count,64),(len(pub),extract.side_size)]
            tmp=[p.with_suffix('.pending') for p in files]
            arrays=[np.lib.format.open_memmap(p,mode='w+',dtype=np.float16,shape=s) for p,s in zip(tmp,shapes)]
            with torch.inference_mode():
                for at in range(0,len(pub),96):
                    ids=slice(at,at+96)
                    t,side=extract(*(torch.as_tensor(a[ids].copy(),device='cuda') for a in (pub,raw,mask)))
                    for arr,val in zip(arrays,(t,side)):
                        data=val.cpu().half().numpy()
                        if not np.isfinite(data).all():raise ValueError('Nonfinite per-window cache')
                        arr[ids]=data
            for arr in arrays:arr.flush()
            for src,dst in zip(tmp,files):os.replace(src,dst)
    return [torch.from_numpy(np.load(path)).to('cuda') for path in files]


def sampling(y,g,rows,exponent):
    labels=y[rows];groups=g[rows]
    w=np.zeros(len(rows))
    for label in np.unique(labels):
        ix=np.flatnonzero(labels==label)
        _,inv,counts=np.unique(groups[ix],return_inverse=True,return_counts=True)
        a=counts[inv].astype(float)**(-exponent)
        w[ix]=a/a.sum()
    return w/w.sum()


def fit_method(task,method,base,info,tr,va,seed,dest):
    if method.startswith('core_sinc'):
        from sinc_evidence import fit_sinc
        return fit_sinc(task,method,base,info,tr,va,seed,dest)
    if method.startswith('core_evoked'):
        from evoked import fit_evoked
        return fit_evoked(task,method,base,info,tr,va,seed,dest)
    if method.startswith('core_quality'):
        from quality import fit_quality
        return fit_quality(task,method,base,info,tr,va,seed,dest)
    if method.startswith('event_'):
        from sleep_events import fit_events
        return fit_events(task,method,base,info,tr,va,seed,dest)
    if method.startswith('core_subject'):
        from subjects import fit_subjects
        return fit_subjects(task,method,base,info,tr,va,seed,dest)
    if method.startswith('ss_complex'):
        from complex_response import fit_complex
        return fit_complex(task,method,base,info,tr,va,seed,dest)
    if method.startswith('spectral_'):
        from spectral import fit_spectral
        return fit_spectral(task,method,base,info,tr,va,seed,dest)
    if method.startswith(('st_harm','reve_harm')):
        from response import fit_response
        return fit_response(task,method,base,info,tr,va,seed,dest)
    if method.startswith('domain_'):
        from domain import fit_domain
        return fit_domain(task,method,base,info,tr,va,seed,dest)
    if method.startswith(('st_','reve_')):
        from sequence import train_st
        return train_st(task,method,base,info,tr,va,seed,dest)
    if method.startswith('ref_'):
        from finalize_models import refit
        import predict
        pkg=Path(predict.__file__).resolve().parent
        cfg=dict(json.loads((pkg/'training/train_config.yaml').read_text())['tasks'][task])
        from recipes import ref_epochs
        cfg['epochs']=ref_epochs(method,cfg['epochs'])
        refit(task,cfg,tr,dest,seed,'cuda')
        if not len(va):return None
        model=predict.Predictor(pkg,dest/'model.pt',info,cfg['architecture'],'cuda')
        raw=np.load(base/'x.npy',mmap_mode='r');mask=np.load(base/'mask.npy',mmap_mode='r')
        return np.concatenate([predict.predict(model,dict(data=raw[ix],channel_mask=mask[ix])).numpy()
                               for ix in np.array_split(va,(len(va)+63)//64)])
    if method.startswith('corr_'):
        from covariance import fit_cov
        return fit_cov(task,method,base,info,tr,va,seed,dest)
    if method.startswith('harm_'):
        from response import fit_response
        return fit_response(task,method,base,info,tr,va,seed,dest)
    if method.startswith('wave_'):
        from waveform import train_wave
        return train_wave(task,method,base,info,tr,va,seed,dest)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    extract=WindowFeatures(info).cuda()
    tokens,side=features_for(task,base,extract)
    y=np.load(base/'y.npy');groups=np.load(base/'groups.npy')
    n_labels=len(info['label_values'])
    width=48 if method.endswith('small') else 64
    dropout=.35 if 'regular' in method else .22
    model=TokenClassifier(extract,n_labels,method,width,dropout).cuda()
    subset=tr if len(tr)<=8192 else rng.choice(tr,8192,replace=False)
    with torch.no_grad():
        x=tokens[subset].float();s=side[subset].float()
        model.center.copy_(x.mean(0));model.invscale.copy_(x.std(0).clamp_min(.025).reciprocal())
        model.side_center.copy_(s.mean(0));model.side_invscale.copy_(s.std(0).clamp_min(.08).reciprocal())
        del x,s
    lr=.0012 if width==48 else .0008
    epochs=32 if 'long' in method else 16
    rows_per_epoch=min(len(tr),8192)
    weight=sampling(y,groups,tr,.6 if 'regular' not in method else .85)
    target=torch.as_tensor(y,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.035)
    for epoch in range(epochs):
        model.train()
        for pg in opt.param_groups:pg['lr']=lr*(.12+.88*(1+math.cos(math.pi*epoch/epochs))*.5)*min(1.,(epoch+1)/2)
        sampled=rng.choice(tr,rows_per_epoch,replace=True,p=weight)
        for ix in np.array_split(sampled,(len(sampled)+127)//128):
            logits,pm=model(tokens[ix],side[ix])
            loss=F.cross_entropy(logits,target[ix],label_smoothing=.07)+.06*pm
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
    torch.save(dict(kind='public_pool',method=method,width=width,dropout=dropout,task=task,state=model.cpu().state_dict()),dest/'model.pt')
    model.cuda().eval()
    if not len(va):return None
    with torch.inference_mode():
        return torch.cat([model(tokens[part],side[part])[0].cpu() for part in np.array_split(va,(len(va)+127)//128)]).numpy()
