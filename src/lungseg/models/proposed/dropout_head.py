"""Multi-level spatial dropout head for informative MC-dropout uncertainty.

Rationale (paper §uncertainty): SegResNet's single stem dropout produces a
spatially uniform u0 that cannot localize boundaries. This head applies
Dropout3d at three resolutions of an encoder feature map and fuses them,
so MC-dropout variance is spatially sharp (AUROC gate >= 0.75).
"""
import torch
import torch.nn.functional as F
from torch import nn


class _DropBlock(nn.Module):
    def __init__(self, ch, drop=0.2):
        super().__init__()
        self.conv = nn.Conv3d(ch, ch, 3, padding=1, bias=False)
        self.norm = nn.InstanceNorm3d(ch, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.drop = nn.Dropout3d(drop)

    def forward(self, x):
        return self.drop(self.act(self.norm(self.conv(x))))


class UncertaintyHead(nn.Module):
    """Encoder features -> tumor logits, with dropout at 3 scales.

    Multi-scale dropout is essential: it makes the MC sample variance depend on
    local texture (edge vs. interior), which is what region selection needs.
    """

    def __init__(self, in_ch, hidden=32, drop=0.2):
        super().__init__()
        self.b0 = _DropBlock(in_ch, drop)
        self.down1 = nn.Conv3d(in_ch, hidden, 3, stride=2, padding=1, bias=False)
        self.b1 = _DropBlock(hidden, drop)
        self.down2 = nn.Conv3d(hidden, hidden, 3, stride=2, padding=1, bias=False)
        self.b2 = _DropBlock(hidden, drop)

        self.up1 = nn.ConvTranspose3d(hidden, hidden, 2, stride=2)
        self.up2 = nn.ConvTranspose3d(hidden, in_ch, 2, stride=2)
        self.fuse = nn.Sequential(
            nn.Conv3d(in_ch + hidden + hidden, hidden, 3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.out = nn.Conv3d(hidden, 1, 1)

    def forward(self, feat):
        f0 = self.b0(feat)
        f1 = self.b1(self.down1(feat))
        f2 = self.b2(self.down2(self.down1(feat)))
        u1 = self.up1(f2) + f1
        u0 = self.up2(u1) + f0
        u0 = F.interpolate(u0, size=feat.shape[-3:], mode="trilinear", align_corners=False)
        f = self.fuse(torch.cat([feat, f0, u0], dim=1))
        return self.out(f)