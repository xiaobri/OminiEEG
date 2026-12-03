"""Packaged sensor feature mapping that also exposes fixed single-window correlation descriptors."""
import torch
from torch import nn
from band_contrast import BandContrast
from model import Features


class ClinicalSensors(nn.Module):
    def __init__(self,info,connect):
        super().__init__()
        self.band=BandContrast(info)
        self.extra=Features(info) if connect else None

    def forward(self,x,mask):
        value=self.band(x,mask).half().float()
        if self.extra is not None:
            value=torch.cat((value,self.extra(x,mask).float()),1)
        return value
