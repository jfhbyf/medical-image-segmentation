import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)

class AttentionGate(nn.Module):
    def __init__(self, f_g, f_x, f_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(f_g, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.W_x = nn.Sequential(nn.Conv2d(f_x, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, 1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        a = self.relu(g1 + x1)
        a = self.psi(a)
        return x * a

class AttentionUNet(nn.Module):
    def __init__(self, in_c=3, out_c=1, base=48):
        super().__init__()
        b = base
        self.enc1 = DoubleConv(in_c, b)
        self.enc2 = DoubleConv(b, b*2)
        self.enc3 = DoubleConv(b*2, b*4)
        self.enc4 = DoubleConv(b*4, b*8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(b*8, b*16)

        self.up4 = nn.ConvTranspose2d(b*16, b*8, 2, stride=2)
        self.ag4  = AttentionGate(f_g=b*8, f_x=b*8, f_int=b*4)
        self.dec4 = DoubleConv(b*16, b*8)

        self.up3 = nn.ConvTranspose2d(b*8, b*4, 2, stride=2)
        self.ag3  = AttentionGate(f_g=b*4, f_x=b*4, f_int=b*2)
        self.dec3 = DoubleConv(b*8, b*4)

        self.up2 = nn.ConvTranspose2d(b*4, b*2, 2, stride=2)
        self.ag2  = AttentionGate(f_g=b*2, f_x=b*2, f_int=b)
        self.dec2 = DoubleConv(b*4, b*2)

        self.up1 = nn.ConvTranspose2d(b*2, b, 2, stride=2)
        self.ag1  = AttentionGate(f_g=b, f_x=b, f_int=b//2)
        self.dec1 = DoubleConv(b*2, b)

        self.out = nn.Conv2d(b, out_c, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        bn = self.bottleneck(self.pool(e4))

        d4 = self.up4(bn)
        d4 = self.dec4(torch.cat([self.ag4(d4, e4), d4], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([self.ag3(d3, e3), d3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([self.ag2(d2, e2), d2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([self.ag1(d1, e1), d1], dim=1))

        return self.out(d1)