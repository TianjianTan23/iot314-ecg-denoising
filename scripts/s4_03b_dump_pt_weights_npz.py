# -*- coding: utf-8 -*-
"""Dump PyTorch seed1_B weights to npz for TF converter venv (no torch there)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
WORK = Path(__file__).resolve().parents[1]
blob = torch.load(WORK/"weights/seed1_B_best.pt", map_location="cpu", weights_only=True)
sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
names = {
    "e0": "e0.conv", "e1": "e1.conv", "e2": "e2.conv", "e3": "e3.conv",
    "b1": "b1.conv", "b2": "b2.conv", "c2": "c2.conv", "c1": "c1.conv",
    "c0": "c0.conv", "out": "out.conv",
}
out = {}
for short, prefix in names.items():
    out[f"{short}_weight"] = sd[f"{prefix}.weight"].detach().cpu().numpy().astype(np.float32)
    out[f"{short}_bias"] = sd[f"{prefix}.bias"].detach().cpu().numpy().astype(np.float32)
path = WORK/"weights/seed1_B_best_np.npz"
np.savez(path, **out)
print("wrote", path, "keys", sorted(out.keys()))
