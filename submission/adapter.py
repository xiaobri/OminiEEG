"""A single shortlisted task model, loaded together with its declared public backbone."""
from pathlib import Path

import torch
from torch import nn

from foundation import Foundation
from steady import global_summary


class ResearchAdapter(nn.Module):
    def __init__(self,info,assets,checkpoint,method):
        super().__init__()
        if checkpoint.get('task')!=info['dataset'] or checkpoint.get('method')!=method:
            raise ValueError('Task, training method and checkpoint do not match')
        self.info=info;self.kind=checkpoint['kind'];self.head_method=method
        classes=len(info['label_values'])
        assets=Path(assets)
        if self.kind=='domain':
            from domain import DomainModel
            self.head=DomainModel(info,assets,checkpoint)
            return
        if self.kind in ('st_eegformer','reve'):
            from sequence import STEncoder,STClassifier,ReveFeatures
            self.back=(ReveFeatures if self.kind=='reve' else STEncoder)(info,assets)
            self.head=STClassifier(self.back.dim,classes,method)
            self.head.load_state_dict(checkpoint['head'])
            tensors=dict(self.back.named_parameters())
            depth=3 if 'deep' in method else 1
            if 'tune' in method:
                self.back.requires_grad_(False)
                layers=self.back.back.transformer.layers if self.kind=='reve' else self.back.blocks
                layers[-depth:].requires_grad_(True)
                expected={k for k,p in tensors.items() if p.requires_grad}
            else:expected=set()
            if expected!=set(checkpoint['delta']):raise ValueError('Incomplete encoder adaptation')
            with torch.no_grad():
                for k,v in checkpoint['delta'].items():tensors[k].copy_(v)
            return
        if self.kind=='wave_adapter':
            from waveform import WaveAdapter
            self.head=WaveAdapter(info,assets/'cbramod-pretrained.pth',method)
            if set(self.head.delta())!=set(checkpoint['delta']):raise ValueError('Incomplete waveform adaptation')
            current=self.head.state_dict()
            current.update(checkpoint['delta'])
            self.head.load_state_dict(current,strict=True)
            return
        self.response_other=self.kind=='harmonic_response' and method.startswith(('st_harm','reve_harm'))
        if self.response_other:
            from sequence import STEncoder,ReveFeatures
            self.back=(ReveFeatures if method.startswith('reve_') else STEncoder)(info,assets)
        else:
            self.back=Foundation(info,assets/'cbramod-pretrained.pth')
        if self.kind=='sinc_evidence':
            from sinc_evidence import SincEvidence
            self.head=SincEvidence(info,method)
            self.head.load_state_dict(checkpoint['state'])
        elif self.kind=='evoked_readout':
            from evoked import EvokedFeatures,EvokedReadout
            self.extract=EvokedFeatures(info,method)
            self.extract.load_state_dict(checkpoint['source'])
            self.head=EvokedReadout(checkpoint['width'],checkpoint['selected'],classes)
            self.head.load_state_dict(checkpoint['head'])
        elif self.kind=='quality_kernel':
            from quality import QualityFeatures,QualityHead
            self.extract=QualityFeatures(info)
            self.head=QualityHead(checkpoint['width'],checkpoint['random_features'],classes)
            self.head.load_state_dict(checkpoint['state'])
        elif self.kind in ('sleep_events','quality_events'):
            from sleep_events import EventFrames,event_head
            if self.kind=='quality_events':
                from quality_events import QualityFrames
                self.extract=QualityFrames(info)
            elif '_wave_' in method:
                from sleep_cascade import CascadeFrames
                self.extract=CascadeFrames(info)
            elif method.startswith('event_coupling'):
                from sleep_coupling import SleepCouplingFrames
                self.extract=SleepCouplingFrames(info)
            elif method.startswith('event_bipolar'):
                from sleep_montage import BipolarSleepFrames
                self.extract=BipolarSleepFrames(info)
            else:self.extract=EventFrames(info)
            self.head=event_head(method,checkpoint['channels'],checkpoint['features'],checkpoint['public_dim'],classes)
            self.head.load_state_dict(checkpoint['state'])
        elif self.kind=='subject_window':
            from subjects import SubjectHead
            from model import Features
            self.extract=Features(info)
            self.head=SubjectHead(checkpoint['width'])
            self.head.load_state_dict(checkpoint['state'])
        elif self.kind=='complex_stimulus':
            from complex_response import ComplexStimulus
            self.head=ComplexStimulus(info,method)
            self.head.load_state_dict(checkpoint['state'])
        elif self.kind=='spectral_query':
            from spectral import QueryDecoder,SpectralTokens
            self.extract=SpectralTokens(info)
            self.head=QueryDecoder(info,method)
            self.head.load_state_dict(checkpoint['state'])
        elif self.kind=='public_pool':
            from pooling import WindowFeatures,TokenClassifier
            self.extract=WindowFeatures(info)
            self.head=TokenClassifier(self.extract,classes,method,checkpoint['width'],checkpoint['dropout'])
            self.head.load_state_dict(checkpoint['state'])
        elif self.kind=='harmonic_response':
            from response import CombinedTemplates,ResponseClassifier
            self.extract=CombinedTemplates(info,method)
            self.extract.load_state_dict(checkpoint['proto'])
            self.head=ResponseClassifier(checkpoint['dim'],classes,method)
            self.head.load_state_dict(checkpoint['head'])
        elif self.kind=='correlation':
            from covariance import Covariances,CorrelationClassifier
            self.extract=Covariances(info,method)
            self.extract.load_state_dict(checkpoint['proto'])
            self.head=CorrelationClassifier(checkpoint['dim'],classes,method)
            self.head.load_state_dict(checkpoint['head'])
        else:raise ValueError(f'Unsupported submitted model {self.kind}')

    def forward(self,x,mask):
        if self.kind in ('wave_adapter','domain'):return self.head(x.float(),mask)
        if self.kind in ('st_eegformer','reve'):
            with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
                embeddings=self.back(x,mask)
            if 'tune' not in self.head_method:embeddings=embeddings.half()
            return self.head(embeddings.float())
        if self.response_other:
            with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
                vector=self.back(x,mask)
            public=torch.nn.functional.adaptive_avg_pool1d(vector.half().float()[:,None,:],400).squeeze(1)
            return self.head(self.extract(x,mask),public,self.extract.harm.near)
        public=self.back(x,mask).half().float()
        if self.kind=='sinc_evidence':
            return self.head(x,mask,global_summary(public,self.info))[0]
        if self.kind=='evoked_readout':
            return self.head(self.extract(x,mask).half(),global_summary(public,self.info))
        if self.kind in ('sleep_events','quality_events'):
            from neural import compact_public
            local = self.extract(x, mask).half()
            if self.head_method.startswith('event_bipolar'):
                montage = self.extract.base if '_wave_' in self.head_method else self.extract
                paired = mask[:, montage.first] & mask[:, montage.second]
                available = torch.cat((mask, paired), dim=1)
                # A missing lead gets the neutral value used by source-domain channel dropout.
                local = torch.where(available[:, :, None, None], local, self.head.mu)
            return self.head(local, compact_public(public, self.info))
        if self.kind in ('subject_window','quality_kernel'):
            return self.head(self.extract(x,mask),public)
        if self.kind=='complex_stimulus':
            return self.head(x,mask,global_summary(public,self.info))
        if self.kind=='spectral_query':
            return self.head(self.extract(x,mask).half(),public)
        if self.kind=='public_pool':
            tokens,side=self.extract(public,x,mask)
            return self.head(tokens.half(),side.half())[0]
        if self.kind=='harmonic_response':
            return self.head(self.extract(x,mask),global_summary(public,self.info),self.extract.harm.near)
        z=self.extract(x,mask).half().float()
        p=global_summary(public,self.info).half().float()
        return self.head(z,p)[0]
