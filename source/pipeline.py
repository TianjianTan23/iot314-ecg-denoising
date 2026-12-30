# -*- coding: utf-8 -*-
"""End-to-end differentiable denoise pipeline."""
from __future__ import annotations
import torch
import torch.nn as nn
from frontend import (
    frontend_features_torch, reconstruct_from_detail_torch,
)
from model import LightUNet

class DenoisePipeline(nn.Module):
    def __init__(self, fir_coeff: torch.Tensor):
        super().__init__()
        self.register_buffer("h", fir_coeff.float())
        self.cnn = LightUNet()

    def forward(self, x: torch.Tensor):
        """x: (B, 3600) noisy. Returns y, v, b, g, r."""
        u, b, v, g = frontend_features_torch(x, self.h)
        z = torch.stack([v / g.unsqueeze(-1), b / g.unsqueeze(-1)], dim=-1)
        r_norm = self.cnn(z)
        r = r_norm * g.unsqueeze(-1)
        y = reconstruct_from_detail_torch(v + r, self.h)
        return y, v, b, g, r

    def forward_r0(self, x: torch.Tensor):
        u, b, v, g = frontend_features_torch(x, self.h)
        y = reconstruct_from_detail_torch(v, self.h)
        return y, v, b, g
