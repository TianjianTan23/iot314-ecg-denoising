# -*- coding: utf-8 -*-
"""Vectorized host integer inference for W16A16 / W4A4 with overflow audit."""
from __future__ import annotations
from typing import Dict, Optional, Tuple, Any, List
import numpy as np
from quant_utils import (
    quantize_symmetric_per_channel, choose_asymmetric_scale_zp,
    quantize_asymmetric, dequantize, round_half_even,
)

def same_pad_lr(length, kernel, stride):
    if length % stride == 0:
        pad_total = max(kernel - stride, 0)
    else:
        pad_total = max(kernel - (length % stride), 0)
    left = pad_total // 2
    right = pad_total - left
    if stride == 2 and kernel == 7 and length % 2 == 0:
        left, right = 2, 3
    return left, right

def conv_int64(x_q, w_q, b_q, in_zp, k, s):
    """x_q (B,Cin,1,L) int64, w_q (Cout,Cin,1,K), b_q (Cout,) -> acc (B,Cout,1,outL) int64"""
    B, Cin, _, L = x_q.shape
    Cout, _, _, K = w_q.shape
    left, right = same_pad_lr(L, k, s)
    if left or right:
        xp = np.pad(x_q, ((0,0),(0,0),(0,0),(left,right)), constant_values=int(in_zp))
    else:
        xp = x_q
    x0 = xp.astype(np.int64) - np.int64(in_zp)
    out_L = (xp.shape[-1] - K) // s + 1
    # im2col
    cols = np.zeros((B, Cin, K, out_L), dtype=np.int64)
    for ki in range(K):
        cols[:, :, ki, :] = x0[:, :, 0, ki:ki + s*out_L:s]
    # w: (Cout,Cin,K)
    w2 = w_q[:, :, 0, :].astype(np.int64)
    # acc[b,co,t] = sum_{ci,k} cols[b,ci,k,t] * w2[co,ci,k]
    acc = np.einsum("bckt,ock->bot", cols, w2, optimize=True)
    acc = acc[:, :, None, :] + b_q.reshape(1, -1, 1, 1).astype(np.int64)
    acc_nobias = acc - b_q.reshape(1, -1, 1, 1).astype(np.int64)
    return acc, acc_nobias

class IntCNN:
    def __init__(self, bits_w: int, bits_a: int, acc_bits: int, hyp_bits: Optional[int], label: str):
        self.bits_w = bits_w; self.bits_a = bits_a
        self.acc_bits = acc_bits; self.hyp_bits = hyp_bits; self.label = label
        self.w = {}; self.b = {}
        self.wq = {}; self.wscale = {}; self.bq = {}
        self.act: Dict[str, Tuple[float,int]] = {}
        self.sat: Dict[str, Dict[str,int]] = {}
        self.ov_stats: Dict[str, Dict[str,int]] = {}
        self.first_overflow = None
        self.hyp_overflow_count = 0
        self.layer_extrema: Dict[str, Dict[str, Any]] = {}

    def load_fp32(self, sd):
        m = {"e0":"e0.conv","e1":"e1.conv","e2":"e2.conv","e3":"e3.conv","b1":"b1.conv",
             "b2":"b2.conv","c2":"c2.conv","c1":"c1.conv","c0":"c0.conv","out":"out.conv"}
        for k,p in m.items():
            self.w[k] = sd[f"{p}.weight"].detach().cpu().numpy().astype(np.float64)
            self.b[k] = sd[f"{p}.bias"].detach().cpu().numpy().astype(np.float64)

    def set_ranges(self, ranges: Dict[str, Dict[str, float]]):
        needed = ["input","e0","e1","e2","e3","b1","b2_pre_add","b","c2_pre_add","d2",
                  "c1_pre_add","d1","c0_pre_add","d0","out"]
        for name in needed:
            s, zp = choose_asymmetric_scale_zp(ranges[name]["min"], ranges[name]["max"], self.bits_a)
            self.act[name] = (s, zp)

    def build(self):
        for name, w in self.w.items():
            wq, ws = quantize_symmetric_per_channel(w, self.bits_w)
            self.wq[name] = wq; self.wscale[name] = ws

    def _note_acc(self, name, acc, win_offset):
        amin = int(acc.min()); amax = int(acc.max()); aabs = int(np.max(np.abs(acc)))
        ex = self.layer_extrema.setdefault(name, {"min": amin, "max": amax, "max_abs": aabs,
                                                  "min_win": win_offset, "max_win": win_offset})
        if amin < ex["min"]:
            ex["min"] = amin; ex["min_win"] = win_offset
        if amax > ex["max"]:
            ex["max"] = amax; ex["max_win"] = win_offset
        if aabs > ex["max_abs"]:
            ex["max_abs"] = aabs
        lo = -(1 << (self.acc_bits - 1)); hi = (1 << (self.acc_bits - 1)) - 1
        n_lo = int(np.sum(acc < lo)); n_hi = int(np.sum(acc > hi))
        st = self.ov_stats.setdefault(name, {"n_below_actual":0,"n_above_actual":0,"n_below_hyp":0,"n_above_hyp":0})
        st["n_below_actual"] += n_lo; st["n_above_actual"] += n_hi
        if (n_lo or n_hi) and self.first_overflow is None:
            flat = acc.ravel()
            mask = (flat < lo) | (flat > hi)
            idx = int(np.argmax(mask))
            self.first_overflow = {"layer": name, "value": int(flat[idx]), "bits": self.acc_bits,
                                  "window_offset": win_offset, "flat_index": idx}
        if self.hyp_bits is not None:
            hlo = -(1 << (self.hyp_bits - 1)); hhi = (1 << (self.hyp_bits - 1)) - 1
            hb = int(np.sum(acc < hlo)); ha = int(np.sum(acc > hhi))
            st["n_below_hyp"] += hb; st["n_above_hyp"] += ha
            self.hyp_overflow_count += hb + ha

    def _conv(self, x_q, name, in_name, out_name, k, s, win_offset=0, force_in=None):
        in_s, in_zp = self.act[in_name] if force_in is None else force_in
        out_s, out_zp = self.act[out_name]
        wq = self.wq[name]; ws = self.wscale[name]
        bias_scale = in_s * ws
        bq = round_half_even(self.b[name] / bias_scale).astype(np.int64)
        self.bq[name] = bq
        acc, acc_nb = conv_int64(x_q, wq, bq, in_zp, k, s)
        self._note_acc(name, acc, win_offset)
        # requant FP64
        M = (in_s * ws) / out_s
        qmin = -(1 << (self.bits_a - 1)); qmax = (1 << (self.bits_a - 1)) - 1
        qf = acc.astype(np.float64) * M.reshape(1, -1, 1, 1) + out_zp
        qr = round_half_even(qf)
        q = np.clip(qr, qmin, qmax).astype(np.int64)
        d = self.sat.setdefault(name, {"n":0,"clip_lo":0,"clip_hi":0,"hit_lo":0,"hit_hi":0})
        d["n"] += int(q.size)
        d["clip_lo"] += int(np.sum(qr < qmin)); d["clip_hi"] += int(np.sum(qr > qmax))
        d["hit_lo"] += int(np.sum(q == qmin)); d["hit_hi"] += int(np.sum(q == qmax))
        return q

    def _add_relu(self, a_q, a_name, b_q, b_name, out_name, relu=True):
        as_, az = self.act[a_name]; bs, bz = self.act[b_name]; os_, oz = self.act[out_name]
        s = (a_q.astype(np.float64) - az) * as_ + (b_q.astype(np.float64) - bz) * bs
        qmin = -(1 << (self.bits_a - 1)); qmax = (1 << (self.bits_a - 1)) - 1
        qr = round_half_even(s / os_ + oz)
        q = np.clip(qr, qmin, qmax).astype(np.int64)
        if relu:
            q = np.maximum(q, oz).astype(np.int64)
        return q

    def forward(self, z_fp32: np.ndarray, win_offset: int = 0) -> np.ndarray:
        z = np.transpose(z_fp32, (0, 2, 1))[:, :, None, :]
        in_s, in_zp = self.act["input"]
        x = quantize_asymmetric(z, in_s, in_zp, self.bits_a)
        e0 = self._conv(x, "e0", "input", "e0", 9, 1, win_offset)
        e0 = np.maximum(e0, self.act["e0"][1])
        e1 = self._conv(e0, "e1", "e0", "e1", 7, 2, win_offset)
        e1 = np.maximum(e1, self.act["e1"][1])
        e2 = self._conv(e1, "e2", "e1", "e2", 7, 2, win_offset)
        e2 = np.maximum(e2, self.act["e2"][1])
        e3 = self._conv(e2, "e3", "e2", "e3", 7, 2, win_offset)
        e3 = np.maximum(e3, self.act["e3"][1])
        b1 = self._conv(e3, "b1", "e3", "b1", 15, 1, win_offset)
        b1 = np.maximum(b1, self.act["b1"][1])
        b2 = self._conv(b1, "b2", "b1", "b2_pre_add", 15, 1, win_offset)
        b = self._add_relu(b2, "b2_pre_add", e3, "e3", "b", True)
        up2 = np.repeat(b, 2, axis=-1)
        c2 = self._conv(up2, "c2", "b", "c2_pre_add", 7, 1, win_offset)  # in scale = b
        d2 = self._add_relu(c2, "c2_pre_add", e2, "e2", "d2", True)
        up1 = np.repeat(d2, 2, axis=-1)
        c1 = self._conv(up1, "c1", "d2", "c1_pre_add", 7, 1, win_offset)
        d1 = self._add_relu(c1, "c1_pre_add", e1, "e1", "d1", True)
        up0 = np.repeat(d1, 2, axis=-1)
        c0 = self._conv(up0, "c0", "d1", "c0_pre_add", 7, 1, win_offset)
        d0 = self._add_relu(c0, "c0_pre_add", e0, "e0", "d0", True)
        r = self._conv(d0, "out", "d0", "out", 9, 1, win_offset)
        out_s, out_zp = self.act["out"]
        return dequantize(r, out_s, out_zp)[:, 0, 0, :]

    def export_params(self) -> Dict[str, Any]:
        acts = {k: {"scale": float(v[0]), "zp": int(v[1]), "bits": self.bits_a} for k,v in self.act.items()}
        weights = {}
        for name in self.wq:
            weights[name] = {
                "w_scale": self.wscale[name].tolist(),
                "w_q_sha256": __import__("hashlib").sha256(np.ascontiguousarray(self.wq[name]).tobytes()).hexdigest(),
                "bias_q": self.bq.get(name, np.array([])).astype(np.int64).tolist() if name in self.bq else None,
                "w_shape": list(self.wq[name].shape),
            }
        return {
            "label": self.label, "bits_w": self.bits_w, "bits_a": self.bits_a,
            "acc_bits": self.acc_bits, "hyp_bits": self.hyp_bits,
            "activations": acts, "weights": weights,
            "rounding": "nearest_ties_to_even", "rescale": "fp64",
            "sat": self.sat, "ov_stats": self.ov_stats,
            "layer_extrema": {k: {kk: (int(vv) if not isinstance(vv, str) else vv) for kk,vv in d.items()} for k,d in self.layer_extrema.items()},
            "first_overflow": self.first_overflow,
            "hyp_overflow_count": self.hyp_overflow_count,
        }
