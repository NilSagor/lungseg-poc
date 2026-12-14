"""SegResNet baseline (implemented in Phase 14)."""

import torch
from torch import nn
from monai.networks.nets import SegResNet
from lungseg.models.proposed.dropout_head import UncertaintyHead

class SegResNetSeg(nn.Module):
    """SegResNet + uncertainty head for informative MC-dropout.

    Dropout is off at inference for the deterministic baseline; the head's
    dropout stays on under `_dropout_train_only` for the MC passes.
    """

    def __init__(self, init_filters=16, use_uncertainty_head=True):
        super().__init__()
        self.trunk = SegResNet(spatial_dims=3, in_channels=1, out_channels=1,
                               init_filters=init_filters, dropout_prob=0.0)
        self.use_uncertainty_head = use_uncertainty_head
        if use_uncertainty_head:
            # SegResNet's encoder output is 16*init_filters channels
            self.head = UncertaintyHead(in_ch=16 * init_filters, hidden=32, drop=0.2)

    def forward(self, x):
        feat = self.trunk.encode(x) if hasattr(self.trunk, "encode") else None
        if not self.use_uncertainty_head or feat is None:
            return self.trunk(x)
        return self.head(feat) if isinstance(feat, torch.Tensor) else self.trunk(x)