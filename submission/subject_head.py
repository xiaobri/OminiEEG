"""One fixed window discriminant fitted with source-participant covariance estimates."""
import math
import torch
from torch import nn


class SubjectDiscriminant(nn.Module):
    def __init__(self, columns, width, nonlinear, classes):
        super().__init__()
        self.register_buffer("columns",torch.zeros(columns,dtype=torch.long))
        self.register_buffer("center",torch.zeros(columns))
        self.register_buffer("inv",torch.ones(columns))
        self.register_buffer("mapping",torch.zeros(columns,nonlinear))
        self.register_buffer("phase",torch.zeros(nonlinear))
        self.register_buffer("coef",torch.zeros(columns+nonlinear,classes))
        self.register_buffer("bias",torch.zeros(classes))

    def embedding(self,x):
        z=((x[...,self.columns]-self.center)*self.inv).clamp(-5,5)
        if self.phase.numel():
            phi=torch.cos(z@self.mapping+self.phase)*math.sqrt(2.)
            z=torch.cat((z,phi),1)
        return z

    def forward(self,sensor,public):
        z=self.embedding(torch.cat((sensor.float(),public.float()),1))
        return z@self.coef+self.bias
