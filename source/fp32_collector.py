# -*- coding: utf-8 -*-
"""FP32 forward with intermediate activation collection for calibration ranges."""
from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn.functional as F
from model import LightUNet, same_pad_1d

class CollectingUNet(LightUNet):
    def __init__(self):
        super().__init__()
        self.acts: Dict[str, torch.Tensor] = {}
        self.collect = False

    def _save(self, name, t):
        if self.collect:
            self.acts[name] = t.detach()

    def forward(self, z):
        if z.dim() == 3:
            x = z.permute(0, 2, 1).unsqueeze(2)
        else:
            x = z
        self._save("input", x)
        e0 = self.e0(x); self._save("e0", e0)
        e1 = self.e1(e0); self._save("e1", e1)
        e2 = self.e2(e1); self._save("e2", e2)
        e3 = self.e3(e2); self._save("e3", e3)
        b1 = self.b1(e3); self._save("b1", b1)
        b2_pre = self.b2(b1); self._save("b2_pre_add", b2_pre)
        b = F.relu(b2_pre + e3); self._save("b", b)
        up2 = self._upsample(b); self._save("b_up", up2)
        c2_pre = self.c2(up2); self._save("c2_pre_add", c2_pre)
        d2 = F.relu(c2_pre + e2); self._save("d2", d2)
        up1 = self._upsample(d2); self._save("d2_up", up1)
        c1_pre = self.c1(up1); self._save("c1_pre_add", c1_pre)
        d1 = F.relu(c1_pre + e1); self._save("d1", d1)
        up0 = self._upsample(d1); self._save("d1_up", up0)
        c0_pre = self.c0(up0); self._save("c0_pre_add", c0_pre)
        d0 = F.relu(c0_pre + e0); self._save("d0", d0)
        r = self.out(d0); self._save("out", r)
        return r.squeeze(2).squeeze(1)
