"""CIFAR geometry compatible with the 8 matched depth triples at widths 16,32,64."""
import torch as t
from torch import nn
from frozen_zoo import _init_module
class Block(nn.Module):
    def __init__(self,a,b,s,skip):
        super().__init__()
        self.branch=nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b))
        self.skip=skip
        self.down=a!=b
    def forward(self,x):
        y=self.branch(x)
        if self.skip:y=y+(self.shortcut(x) if self.down else x)
        return y.relu()
class Net(nn.Module):
    def __init__(self,depths,skip):
        super().__init__()
        self.conv=nn.Conv2d(3,16,3,1,1,bias=False); self.bn0=nn.BatchNorm2d(16)
        a=16
        layers=[]
        for b,n in zip([16,32,64],depths):
            for _ in range(n):
                layers.append(Block(a,b,1 if a==b else 2,skip));a=b
        self.body=nn.Sequential(*layers);self.head=nn.Linear(64,10)
        self.apply(_init_module)
        # Instantiate projections last. Common branch and classifier weights match across skip conditions.
        if skip:
            for block in layers:
                if block.down:
                    b=block.branch[0].out_channels
                    block.shortcut=nn.Sequential(nn.Conv2d(b//2,b,1,2,bias=False),nn.BatchNorm2d(b))
                    block.shortcut.apply(_init_module)
    def forward(self,x):
        return self.head(self.body(self.bn0(self.conv(x)).relu()).mean((2,3)))
