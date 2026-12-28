import torch, torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)

class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=48):
        super().__init__()
        self.d1 = DoubleConv(in_ch, base); self.d2 = DoubleConv(base, base * 2)
        self.d3 = DoubleConv(base * 2, base * 4); self.d4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.u1 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2); self.c1 = DoubleConv(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2); self.c2 = DoubleConv(base * 4, base * 2)
        self.u3 = nn.ConvTranspose2d(base * 2, base,     2, 2); self.c3 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.d1(x); x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2)); x4 = self.d4(self.pool(x3))
        u = self.c1(torch.cat([self.u1(x4), x3], 1))
        u = self.c2(torch.cat([self.u2(u),  x2], 1))
        u = self.c3(torch.cat([self.u3(u),  x1], 1))
        return self.out(u)