# -*- coding: utf-8 -*-
"""Charbonnier losses and orthonormal DCT-II."""
from __future__ import annotations
import math
import numpy as np
import torch
from scipy.fft import dct as scipy_dct
from common import SAMPLES, DCT_KEEP, RHO_EPS, RHO_DELTA

def rho(z: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(z * z + RHO_EPS) - RHO_DELTA

_DCT_MAT = {}

def _dct_matrix(N: int, device, dtype) -> torch.Tensor:
    key = (N, str(device), str(dtype))
    if key in _DCT_MAT:
        return _DCT_MAT[key]
    # Build in float64 on CPU for accuracy, then cast to target
    n = torch.arange(N, dtype=torch.float64)
    k = torch.arange(N, dtype=torch.float64)
    mat = torch.cos(math.pi * (n.view(1, -1) + 0.5) * k.view(-1, 1) / N)
    mat = mat * math.sqrt(2.0 / N)
    mat[0, :] = math.sqrt(1.0 / N)
    mat = mat.to(device=device, dtype=dtype)
    _DCT_MAT[key] = mat
    return mat

def ortho_dct_ii_torch(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal DCT-II along last axis; matches scipy.fft.dct(..., type=2, norm='ortho')."""
    N = x.shape[-1]
    mat = _dct_matrix(N, x.device, x.dtype)
    return x @ mat.T

def ortho_dct_ii_numpy(x: np.ndarray) -> np.ndarray:
    return scipy_dct(x, type=2, norm="ortho", axis=-1)

def dct_agree_with_scipy(max_abs_tol: float = 1e-5) -> tuple[float, bool]:
    """CPU float64 matrix vs SciPy; used in pretrain gate."""
    rng = np.random.RandomState(7)
    e_np = rng.randn(4, SAMPLES).astype(np.float64)
    s = ortho_dct_ii_numpy(e_np)
    e_t = torch.from_numpy(e_np)  # CPU float64
    # force CPU float64 mat
    mat = _dct_matrix(SAMPLES, torch.device("cpu"), torch.float64)
    t = (e_t @ mat.T).numpy()
    max_abs = float(np.max(np.abs(t - s)))
    return max_abs, max_abs < max_abs_tol

def loss_A_per_window(y: torch.Tensor, clean: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    e = (y - clean) / g.unsqueeze(-1)
    return rho(e).sum(dim=-1) / SAMPLES

def loss_B_per_window(y: torch.Tensor, clean: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    e = (y - clean) / g.unsqueeze(-1)
    la = rho(e).sum(dim=-1) / SAMPLES
    E = ortho_dct_ii_torch(e)[:, :DCT_KEEP]
    lb = rho(E).sum(dim=-1) / SAMPLES
    return la + lb

def loss_A_batch(y, clean, g):
    return loss_A_per_window(y, clean, g).mean()

def loss_B_batch(y, clean, g):
    return loss_B_per_window(y, clean, g).mean()
