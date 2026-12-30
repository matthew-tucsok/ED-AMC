"""Student: a small U-Net. Per pixel it predicts (1) rock or not, (2) how deep inside its own rock the pixel is (0..1)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cbr(a, b, s=1, d=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, d, dilation=d, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c, d=1):
        super().__init__()
        self.f = nn.Sequential(cbr(c, c, 1, d), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.f(x))


class Net(nn.Module):
    def __init__(self, c=(20, 40, 72, 112, 144)):
        super().__init__()
        self.stem = cbr(3, c[0], 2)
        self.enc = nn.ModuleList([nn.Sequential(cbr(c[i], c[i + 1], 2), Res(c[i + 1]), Res(c[i + 1], 2 if i == 3 else 1)) for i in range(4)])
        self.lat = nn.ModuleList([nn.Conv2d(c[i + 1], c[i], 1) for i in range(4)])
        self.dec = nn.ModuleList([Res(c[i]) for i in range(4)])
        self.head = nn.Conv2d(c[0], 8, 3, 1, 1)

    def forward(self, x):                          # x: BGR 0..1, N x 3 x 416 x 1024
        f = [self.stem(torch.sqrt(x + 1e-4))]
        for e in self.enc:
            f.append(e(f[-1]))
        y = f[-1]
        for i in (3, 2, 1, 0):
            y = self.dec[i](f[i] + F.interpolate(self.lat[i](y), scale_factor=2.0, mode="nearest"))
        return F.pixel_shuffle(self.head(y), 2)    # N x 2 x 416 x 1024, logits
