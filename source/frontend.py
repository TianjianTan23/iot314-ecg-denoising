# -*- coding: utf-8 -*-
"""Multirate FIR frontend (numpy + differentiable torch)."""
from __future__ import annotations
from typing import Dict, Optional
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import firwin
from common import SAMPLES, FIR_TAPS, MEAN_WIN, EPS_G, sha_arr, EXPECTED_FIR

def make_fir_fp32() -> np.ndarray:
    h = firwin(FIR_TAPS, 50, fs=360, window=("kaiser", 5.65), scale=True).astype(np.float32)
    return np.ascontiguousarray(h)

def load_or_make_fir(ref_path=None) -> np.ndarray:
    if ref_path is not None:
        h = np.load(ref_path)
        h = np.ascontiguousarray(h.astype(np.float32))
    else:
        h = make_fir_fp32()
    digest = sha_arr(h)
    if digest != EXPECTED_FIR:
        raise RuntimeError(f"FIR hash mismatch: {digest} != {EXPECTED_FIR}")
    return h

def H_np(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    pad = (len(h) - 1) // 2
    h64 = np.asarray(h, dtype=np.float64)
    if x.ndim == 1:
        xp = np.pad(x.astype(np.float64), (pad, pad), mode="symmetric")
        return np.convolve(xp, h64, mode="valid")
    xp = np.pad(x.astype(np.float64), ((0, 0), (pad, pad)), mode="symmetric")
    out = np.empty(x.shape, dtype=np.float64)
    for i in range(x.shape[0]):
        out[i] = np.convolve(xp[i], h64, mode="valid")
    return out

def extract_u_np(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    return H_np(x, h)[..., 1::3]

def centred_mean_np(u: np.ndarray, win: int = MEAN_WIN) -> np.ndarray:
    pad = (win - 1) // 2
    ker = np.ones(win, dtype=np.float64) / win
    if u.ndim == 1:
        up = np.pad(u.astype(np.float64), (pad, pad), mode="symmetric")
        return np.convolve(up, ker, mode="valid")
    up = np.pad(u.astype(np.float64), ((0, 0), (pad, pad)), mode="symmetric")
    out = np.empty(u.shape, dtype=np.float64)
    for i in range(u.shape[0]):
        out[i] = np.convolve(up[i], ker, mode="valid")
    return out

def reconstruct_from_detail_np(detail: np.ndarray, h: np.ndarray) -> np.ndarray:
    if detail.ndim == 1:
        up = np.zeros(SAMPLES, dtype=np.float64)
        up[1::3] = detail
        return 3.0 * H_np(up, h)
    B = detail.shape[0]
    up = np.zeros((B, SAMPLES), dtype=np.float64)
    up[:, 1::3] = detail
    return 3.0 * H_np(up, h)

def frontend_features_np(x: np.ndarray, h: np.ndarray):
    u = extract_u_np(x, h)
    b = centred_mean_np(u)
    v = u - b
    g = np.maximum(np.maximum(np.max(np.abs(v), axis=-1), np.max(np.abs(b), axis=-1)), EPS_G)
    return u, b, v, g

def full_pipeline_np(x: np.ndarray, h: np.ndarray, r: Optional[np.ndarray] = None) -> np.ndarray:
    u, b, v, g = frontend_features_np(x, h)
    if r is None:
        r = np.zeros_like(v)
    return reconstruct_from_detail_np(v + r, h), v, b, g

# ---- Torch ----

def _symmetric_pad1d(x: torch.Tensor, pad: int) -> torch.Tensor:
    # x: (B, C, L)
    if pad == 0:
        return x
    left = x[..., :pad].flip(-1)
    right = x[..., -pad:].flip(-1)
    return torch.cat([left, x, right], dim=-1)

def H_torch(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """x: (B, L); h: (K,) on same device/dtype."""
    x_in = x.unsqueeze(1)
    pad = (h.numel() - 1) // 2
    xp = _symmetric_pad1d(x_in, pad)
    weight = h.view(1, 1, -1)
    y = F.conv1d(xp, weight)
    return y.squeeze(1)

def extract_u_torch(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    return H_torch(x, h)[..., 1::3]

def centred_mean_torch(u: torch.Tensor, win: int = MEAN_WIN) -> torch.Tensor:
    pad = (win - 1) // 2
    u_in = u.unsqueeze(1)
    up = _symmetric_pad1d(u_in, pad)
    weight = torch.ones(1, 1, win, dtype=u.dtype, device=u.device) / float(win)
    return F.conv1d(up, weight).squeeze(1)

def reconstruct_from_detail_torch(detail: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    B = detail.shape[0]
    up = detail.new_zeros((B, SAMPLES))
    up = up.clone()
    up[:, 1::3] = detail
    return 3.0 * H_torch(up, h)

def frontend_features_torch(x: torch.Tensor, h: torch.Tensor):
    u = extract_u_torch(x, h)
    b = centred_mean_torch(u)
    v = u - b
    g = torch.maximum(torch.maximum(v.abs().amax(dim=-1), b.abs().amax(dim=-1)), x.new_tensor(EPS_G))
    return u, b, v, g
