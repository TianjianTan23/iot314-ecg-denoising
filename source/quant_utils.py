# -*- coding: utf-8 -*-
"""Quantization helpers: scales, rounding, hashing, state digest."""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
import numpy as np

def sha_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def state_digest_from_sd(sd) -> str:
    h = hashlib.sha256()
    for k, v in sd.items():
        if hasattr(v, "detach"):
            arr = np.ascontiguousarray(v.detach().cpu().numpy())
        else:
            arr = np.ascontiguousarray(np.asarray(v))
        h.update(k.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()

def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def round_half_even(x: np.ndarray) -> np.ndarray:
    """Banker's rounding to nearest int; ties to even. Returns int64."""
    # np.rint uses banker's rounding
    return np.rint(np.asarray(x, dtype=np.float64)).astype(np.int64)

def quantize_symmetric_per_channel(w: np.ndarray, bits: int) -> Tuple[np.ndarray, np.ndarray]:
    """w shape (Cout, ..., Cin...); scale per output channel (axis 0). zp=0.
    Returns q (int), scale (float64, shape Cout).
    """
    qmax = (1 << (bits - 1)) - 1
    w = np.asarray(w, dtype=np.float64)
    # reduce over all axes except 0
    axes = tuple(range(1, w.ndim))
    maxabs = np.max(np.abs(w), axis=axes)
    scale = np.where(maxabs > 0, maxabs / qmax, 1.0)
    q = round_half_even(w / scale.reshape((-1,) + (1,) * (w.ndim - 1)))
    q = np.clip(q, -qmax, qmax).astype(np.int64)
    return q, scale

def choose_asymmetric_scale_zp(xmin: float, xmax: float, bits: int) -> Tuple[float, int]:
    """Signed full range [-2^(b-1), 2^(b-1)-1], interval must include 0."""
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    xmin = float(min(xmin, 0.0))
    xmax = float(max(xmax, 0.0))
    if xmax == xmin:
        return 1.0, 0
    scale = (xmax - xmin) / float(qmax - qmin)
    # zp so that 0 maps near zero: zp = round(-xmin/scale) + qmin?
    # real = (q - zp) * scale  => 0 = (zp_real)*... wait
    # standard: real = (q - zp) * scale, so zp = round(qmin - xmin/scale) clipped
    zp = int(round_half_even(np.array([qmin - xmin / scale]))[0])
    zp = int(np.clip(zp, qmin, qmax))
    return float(scale), zp

def quantize_asymmetric(x: np.ndarray, scale: float, zp: int, bits: int) -> np.ndarray:
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    q = round_half_even(x / scale + zp)
    return np.clip(q, qmin, qmax).astype(np.int64)

def dequantize(q: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return (q.astype(np.float64) - zp) * scale

def noise_bin_lambda(lam: float) -> str:
    if 0.2 <= lam < 0.6:
        return "[0.2,0.6)"
    if 0.6 <= lam < 1.0:
        return "[0.6,1.0)"
    if 1.0 <= lam < 1.5:
        return "[1.0,1.5)"
    if 1.5 <= lam <= 2.0:
        return "[1.5,2.0]"
    return "out_of_range"
