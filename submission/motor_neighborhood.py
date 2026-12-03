"""Inductive motor scalp montage based only on the published channel names."""
import re

import torch
from torch import nn

from montage import Montage
from motor_aligned import AlignedMotor


ROWS = {"FP": -4, "AF": -3, "F": -2, "FT": -1, "FC": -1, "T": 0, "C": 0,
        "TP": 1, "CP": 1, "P": 2, "PO": 3, "O": 4, "I": 5}
BASIC = [p+n for p in ("FC","C","CP") for n in ("5","3","1","Z","2","4","6")]


def position(name):
    match = re.fullmatch(r"(FP|AF|FT|FC|TP|CP|PO|F|T|C|P|O|I)(Z|[0-9]+)",name)
    if not match:
        return None
    row, number = match.groups()
    # Ordering on a symbolic scalp grid. Distances are not measured coordinates.
    side = 0 if number == "Z" else ((int(number)+1)//2) * (1 if int(number)%2==0 else -1)
    return (side, ROWS[row])


class MotorNeighborhood(nn.Module):
    def __init__(self, info, recipe):
        super().__init__()
        names = [re.sub(r"[^A-Z0-9]","", n.upper()) for n in info["channel_names"]]
        points = [position(n) for n in names]
        self.surface = recipe in ("surface","sensorcontrast","gridpool")
        self.core = recipe in ("sensorcore","sensorcontrast","gridpool")
        self.pooled = recipe == "gridpool"
        preferred = (BASIC + ["F3","FZ","F4","P3","PZ","P4","F1","F2","P1","P2"])
        if self.pooled:
            preferred = [p+n for i,p in enumerate(("FC","C","CP")) for n in
                         (("5","3","1","Z","2","4","6") if i%2==0 else ("6","4","2","Z","1","3","5"))] + ["FZ", "PZ", "POZ"]
        order = list(dict.fromkeys([names.index(n) for n in preferred if n in names]+list(range(len(names)))))
        self.register_buffer("order",torch.tensor(order),persistent=False)
        neighbors = torch.zeros(len(names),len(names))
        for i,point in enumerate(points):
            if point is None:
                continue
            ranked = sorted(((q[0]-point[0])**2+.90*(q[1]-point[1])**2,j)
                            for j,q in enumerate(points) if q is not None and j!=i)
            for distance,j in ranked[:4]:
                if distance<=5:
                    neighbors[i,j]=1./max(.5,distance)
        self.register_buffer("neighbors",neighbors,persistent=False)

    def signals(self,x,mask):
        if not self.surface:
            return x
        with torch.autocast(device_type=x.device.type,enabled=False):
            weight=self.neighbors.unsqueeze(0)*mask[:,None,:]
            denom=weight.sum(-1,keepdim=True)
            neighborhood=(weight @ x.float())/denom.clamp_min(1e-6)
            coeff=.22 if self.pooled else .48
            return (x.float()-coeff*torch.where(denom>0,neighborhood,x.float()))*mask.unsqueeze(-1)


class LocalMontage(Montage):
    def __init__(self,info,weights,mode):
        super().__init__(info,weights)
        self.local_montage=MotorNeighborhood(info,mode)
        if self.local_montage.core:
            self.initial.zero_().scatter_(1,self.local_montage.order[:self.size,None],1.)

    def forward(self,x,mask):
        return super().forward(self.local_montage.signals(x,mask),mask)


class LocalAligned(AlignedMotor):
    def __init__(self,info,weights,mode):
        super().__init__(info,weights)
        self.local_montage=MotorNeighborhood(info,mode)
        if self.local_montage.core:
            self.backbone.channels.copy_(self.local_montage.order[:len(self.backbone.channels)])

    def forward(self,x,mask):
        with torch.autocast(device_type=x.device.type,enabled=False):
            x=self.source_filter @ ((x.float()-self.source_center)*mask.unsqueeze(-1))
            x=self.local_montage.signals(x,mask)
        # Source alignment above uses the original published axes and train-only statistics.
        return super(AlignedMotor,self).forward(x,mask)


def build(base,info,weights,recipe):
    modes=("sensorcore","surface","sensorcontrast","gridpool")
    requested=[mode for mode in modes if mode in recipe]
    if not requested:
        return (Montage if base=="montage" else AlignedMotor)(info,weights)
    return (LocalMontage if base=="montage" else LocalAligned)(info,weights,requested[0])
