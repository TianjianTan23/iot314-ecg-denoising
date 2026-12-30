# -*- coding: utf-8 -*-
"""Explicit integer CNN simulation for W16A16 / W4A4 (and optional W8A8 audit).

Not float-conv + fake-quant. Convolution uses de-zero-point integer MAC,
bias add, then requantize to next activation scale. Residual Add requants
both sides to a common scale before add. Nearest-neighbor copies integer codes.
Rescale intermediate may use FP64 (documented).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from quant_utils import (
    quantize_symmetric_per_channel, choose_asymmetric_scale_zp,
    quantize_asymmetric, dequantize, round_half_even, sha_arr,
)

def same_pad_1d(length: int, kernel: int, stride: int) -> Tuple[int, int]:
    if length % stride == 0:
        pad_total = max(kernel - stride, 0)
    else:
        pad_total = max(kernel - (length % stride), 0)
    left = pad_total // 2
    right = pad_total - left
    if stride == 2 and kernel == 7 and length % 2 == 0:
        left, right = 2, 3
    return left, right

LAYER_SPECS = [
    # name, cin, cout, k, stride, relu_after_conv, has_residual_add_before_relu
    ("e0", 2, 4, 9, 1, True, False),
    ("e1", 4, 8, 7, 2, True, False),
    ("e2", 8, 16, 7, 2, True, False),
    ("e3", 16, 24, 7, 2, True, False),
    ("b1", 24, 24, 15, 1, True, False),
    ("b2", 24, 24, 15, 1, False, False),  # then add e3, then relu
    ("c2", 24, 16, 7, 1, False, False),    # after upsample; then add e2, relu
    ("c1", 16, 8, 7, 1, False, False),
    ("c0", 8, 4, 7, 1, False, False),
    ("out", 4, 1, 9, 1, False, False),
]

@dataclass
class TensorQParams:
    scale: float
    zp: int
    bits: int
    name: str = ""

@dataclass
class ConvQParams:
    name: str
    w_q: np.ndarray          # (Cout, Cin, 1, K) int
    w_scale: np.ndarray      # (Cout,)
    bias_q: np.ndarray       # (Cout,) int64/int32 stored as int64
    bias_scale: np.ndarray   # (Cout,) = in_scale * w_scale
    in_scale: float
    in_zp: int
    out_scale: float
    out_zp: int
    bits_w: int
    bits_a: int
    kernel: int
    stride: int
    relu: bool

@dataclass
class CalibStats:
    """Per-tensor min/max from calibration FP32 activations (pre-quant)."""
    mins: Dict[str, float] = field(default_factory=dict)
    maxs: Dict[str, float] = field(default_factory=dict)

    def update(self, name: str, x: np.ndarray):
        mn = float(np.min(x)); mx = float(np.max(x))
        if name in self.mins:
            self.mins[name] = min(self.mins[name], mn)
            self.maxs[name] = max(self.maxs[name], mx)
        else:
            self.mins[name] = mn; self.maxs[name] = mx

class OverflowRecorder:
    def __init__(self, bits_acc_actual: int, bits_acc_hyp: Optional[int] = None):
        self.bits_acc_actual = bits_acc_actual
        self.bits_acc_hyp = bits_acc_hyp
        self.records: List[Dict[str, Any]] = []
        self.first_overflow: Optional[Dict[str, Any]] = None
        self.sat_counts: Dict[str, Dict[str, int]] = {}

    def _bounds(self, bits):
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1

    def note_acc(self, layer: str, kind: str, arr: np.ndarray, window: int):
        amin = int(arr.min()); amax = int(arr.max()); aabs = int(np.max(np.abs(arr)))
        lo, hi = self._bounds(self.bits_acc_actual)
        n_lo = int(np.sum(arr < lo)); n_hi = int(np.sum(arr > hi))
        rec = {
            "layer": layer, "kind": kind, "window": window,
            "min": amin, "max": amax, "max_abs": aabs,
            "n_below_actual": n_lo, "n_above_actual": n_hi,
            "actual_bits": self.bits_acc_actual,
        }
        if self.bits_acc_hyp is not None:
            hlo, hhi = self._bounds(self.bits_acc_hyp)
            rec["n_below_hyp"] = int(np.sum(arr < hlo))
            rec["n_above_hyp"] = int(np.sum(arr > hhi))
            rec["hyp_bits"] = self.bits_acc_hyp
        self.records.append(rec)
        if (n_lo or n_hi) and self.first_overflow is None:
            # find first index
            flat = np.asarray(arr).ravel()
            idx = int(np.argmax((flat < lo) | (flat > hi)))
            self.first_overflow = {**rec, "first_flat_index": idx, "value": int(flat[idx])}

    def note_sat(self, layer: str, before: np.ndarray, after: np.ndarray, qmin: int, qmax: int):
        n = int(before.size)
        n_hi = int(np.sum(before > qmax))
        n_lo = int(np.sum(before < qmin))
        hit_hi = int(np.sum(after == qmax))
        hit_lo = int(np.sum(after == qmin))
        d = self.sat_counts.setdefault(layer, {"n": 0, "clip_hi": 0, "clip_lo": 0, "hit_hi": 0, "hit_lo": 0})
        d["n"] += n; d["clip_hi"] += n_hi; d["clip_lo"] += n_lo
        d["hit_hi"] += hit_hi; d["hit_lo"] += hit_lo


def conv2d_integer(
    x_q: np.ndarray,  # (B, Cin, 1, L) int
    w_q: np.ndarray,  # (Cout, Cin, 1, K)
    bias_q: np.ndarray,  # (Cout,)
    in_zp: int,
    left: int, right: int, stride: int,
    acc_dtype=object,  # python int path via object/int64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (acc_with_bias wide, acc_no_bias, products_minmax_info placeholder, y_len).
    Uses Python int via int64 when safe, else object.
    SAME pad with input zero-point.
    """
    B, Cin, _, L = x_q.shape
    Cout, Cin_w, _, K = w_q.shape
    assert Cin == Cin_w
    # pad
    if left or right:
        pad_val = in_zp
        xp = np.pad(x_q, ((0,0),(0,0),(0,0),(left,right)), mode="constant", constant_values=pad_val)
    else:
        xp = x_q
    Lpad = xp.shape[-1]
    out_L = (Lpad - K) // stride + 1
    # use int64 for products; for W16 may need object
    x0 = xp.astype(np.int64) - np.int64(in_zp)
    w0 = w_q.astype(np.int64)
    acc = np.zeros((B, Cout, 1, out_L), dtype=np.int64)
    # im2col-ish loop over kernel — vectorized over B and spatial via stride tricks when possible
    for ci in range(Cin):
        for k in range(K):
            # gather
            sl = x0[:, ci, 0, k:k + stride * out_L:stride]  # (B, out_L)
            # w0[:, ci, 0, k] -> (Cout,)
            acc[:, :, 0, :] += sl[:, None, :] * w0[None, :, ci, 0, k]
    acc_no_bias = acc.copy()
    acc = acc + bias_q.reshape(1, -1, 1, 1)
    return acc, acc_no_bias, out_L


def requantize_from_acc(
    acc: np.ndarray,
    in_scale: float,
    w_scale: np.ndarray,  # (Cout,)
    out_scale: float,
    out_zp: int,
    bits_a: int,
    use_fp64_rescale: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """acc is integer (in_q - zp_in) * w_q + bias_q, representing real / (in_scale*w_scale).
    real = acc * (in_scale * w_scale_c)
    out_q = round(real/out_scale + out_zp)
    """
    qmin = -(1 << (bits_a - 1))
    qmax = (1 << (bits_a - 1)) - 1
    # rescale per channel
    # M_c = in_scale * w_scale[c] / out_scale
    M = (in_scale * w_scale) / out_scale  # (Cout,)
    if use_fp64_rescale:
        real_div = acc.astype(np.float64) * M.reshape(1, -1, 1, 1)
        q_float = real_div + out_zp
        q_rounded = round_half_even(q_float)
    else:
        raise NotImplementedError("fixed-point rescale not implemented")
    q_clip = np.clip(q_rounded, qmin, qmax).astype(np.int64)
    return q_clip, q_rounded


def add_requant(
    a_q: np.ndarray, a_scale: float, a_zp: int,
    b_q: np.ndarray, b_scale: float, b_zp: int,
    out_scale: float, out_zp: int, bits_a: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bring both to out_scale, add, round, clip."""
    qmin = -(1 << (bits_a - 1))
    qmax = (1 << (bits_a - 1)) - 1
    a_real = (a_q.astype(np.float64) - a_zp) * a_scale
    b_real = (b_q.astype(np.float64) - b_zp) * b_scale
    s = a_real + b_real
    q_float = s / out_scale + out_zp
    q_rounded = round_half_even(q_float)
    q_clip = np.clip(q_rounded, qmin, qmax).astype(np.int64)
    return q_clip, q_rounded


def nearest_upsample_x2_int(x_q: np.ndarray) -> np.ndarray:
    # (B,C,1,L) -> (B,C,1,2L) copy codes
    return np.repeat(x_q, 2, axis=-1)


def apply_relu_int(q: np.ndarray, scale: float, zp: int, bits: int) -> np.ndarray:
    """ReLU in real domain then re-quantize? Design: ReLU after conv/add on real values.
    For integer graph, ReLU typically zeros codes below the code of 0.
    Code of 0 is zp (since real=(q-zp)*scale). So ReLU: q = max(q, zp).
    """
    return np.maximum(q, zp).astype(np.int64)


class IntegerUNet:
    """Build quantized params from FP32 state_dict + calib stats; run integer forward."""

    def __init__(self, bits_w: int, bits_a: int, acc_bits: int, hyp_acc_bits: Optional[int] = None):
        self.bits_w = bits_w
        self.bits_a = bits_a
        self.acc_bits = acc_bits
        self.hyp_acc_bits = hyp_acc_bits
        self.conv_params: Dict[str, ConvQParams] = {}
        self.act_params: Dict[str, TensorQParams] = {}
        self.fp32_weights: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def load_fp32_state(self, sd):
        mapping = {
            "e0": "e0.conv", "e1": "e1.conv", "e2": "e2.conv", "e3": "e3.conv",
            "b1": "b1.conv", "b2": "b2.conv", "c2": "c2.conv", "c1": "c1.conv",
            "c0": "c0.conv", "out": "out.conv",
        }
        for name, prefix in mapping.items():
            w = sd[f"{prefix}.weight"].detach().cpu().numpy().astype(np.float64)  # (Cout,Cin,1,K)
            b = sd[f"{prefix}.bias"].detach().cpu().numpy().astype(np.float64)
            self.fp32_weights[name] = (w, b)

    def set_activation_ranges(self, stats: CalibStats):
        # input z and each post-activation tensor names used in graph
        for name, mn in stats.mins.items():
            mx = stats.maxs[name]
            scale, zp = choose_asymmetric_scale_zp(mn, mx, self.bits_a)
            self.act_params[name] = TensorQParams(scale=scale, zp=zp, bits=self.bits_a, name=name)

    def build_conv_params(self, in_name: str, conv_name: str, out_act_name: str, kernel: int, stride: int, relu: bool):
        w, b = self.fp32_weights[conv_name]
        w_q, w_scale = quantize_symmetric_per_channel(w, self.bits_w)
        in_p = self.act_params[in_name]
        out_p = self.act_params[out_act_name]
        bias_scale = in_p.scale * w_scale
        # quantize bias
        bias_q = round_half_even(b / bias_scale)
        # verify representability roughly
        self.conv_params[conv_name] = ConvQParams(
            name=conv_name, w_q=w_q, w_scale=w_scale, bias_q=bias_q, bias_scale=bias_scale,
            in_scale=in_p.scale, in_zp=in_p.zp, out_scale=out_p.scale, out_zp=out_p.zp,
            bits_w=self.bits_w, bits_a=self.bits_a, kernel=kernel, stride=stride, relu=relu,
        )

    def forward_batch(
        self, z_fp32: np.ndarray, recorder: Optional[OverflowRecorder] = None, window_offset: int = 0
    ) -> np.ndarray:
        """z_fp32: (B, 1200, 2) float -> r_norm (B, 1200) float dequantized output.
        Also returns via side-effect integer codes if needed.
        """
        # quantize input
        inp = self.act_params["input"]
        # layout (B, C, 1, L)
        z = np.transpose(z_fp32, (0, 2, 1))[:, :, None, :]  # (B,2,1,1200)
        x = quantize_asymmetric(z, inp.scale, inp.zp, self.bits_a)

        def run_conv(x_q, cname, act_out_name, apply_relu_flag):
            cp = self.conv_params[cname]
            L = x_q.shape[-1]
            left, right = same_pad_1d(L, cp.kernel, cp.stride)
            acc, acc_nb, out_L = conv2d_integer(x_q, cp.w_q, cp.bias_q, cp.in_zp, left, right, cp.stride)
            if recorder is not None:
                for bi in range(acc.shape[0]):
                    recorder.note_acc(cname, "acc_bias", acc[bi], window_offset + bi)
                    recorder.note_acc(cname, "acc_nobias", acc_nb[bi], window_offset + bi)
                    # check actual overflow
                    lo = -(1 << (recorder.bits_acc_actual - 1))
                    hi = (1 << (recorder.bits_acc_actual - 1)) - 1
                    if recorder.first_overflow is None and ((acc[bi] < lo).any() or (acc[bi] > hi).any()):
                        pass  # already noted in note_acc
            q, q_rounded = requantize_from_acc(acc, cp.in_scale, cp.w_scale, cp.out_scale, cp.out_zp, cp.bits_a)
            if recorder is not None:
                qmin = -(1 << (cp.bits_a - 1)); qmax = (1 << (cp.bits_a - 1)) - 1
                recorder.note_sat(cname + ":requant", q_rounded, q, qmin, qmax)
            if apply_relu_flag:
                # ReLU on quantized: max(q, zp_out) since zp is code for 0
                q = apply_relu_int(q, cp.out_scale, cp.out_zp, cp.bits_a)
            return q

        e0 = run_conv(x, "e0", "e0", True)
        e1 = run_conv(e0, "e1", "e1", True)
        e2 = run_conv(e1, "e2", "e2", True)
        e3 = run_conv(e2, "e3", "e3", True)
        b1 = run_conv(e3, "b1", "b1", True)
        b2 = run_conv(b1, "b2", "b2_pre_add", False)
        # add e3 then relu -> bottleneck
        ap = self.act_params["b"]
        b, _ = add_requant(b2, self.act_params["b2_pre_add"].scale, self.act_params["b2_pre_add"].zp,
                           e3, self.act_params["e3"].scale, self.act_params["e3"].zp,
                           ap.scale, ap.zp, self.bits_a)
        b = apply_relu_int(b, ap.scale, ap.zp, self.bits_a)

        def decode(prev, skip_name, cname, out_name):
            up = nearest_upsample_x2_int(prev)
            # up uses same scale as prev
            # temporarily treat up as having prev's qparams; conv expects in_name matching
            pre = run_conv(up, cname, cname + "_pre_add", False)
            out_p = self.act_params[out_name]
            y, _ = add_requant(
                pre, self.act_params[cname + "_pre_add"].scale, self.act_params[cname + "_pre_add"].zp,
                self._get_skip(skip_name, locals_dict=None),  # placeholder
                0, 0, out_p.scale, out_p.zp, self.bits_a,
            )
            return y

        # manual decode to pass skip tensors
        up2 = nearest_upsample_x2_int(b)
        # For conv after upsample, in_scale should be bottleneck scale
        # Rebuild: temporarily the conv_params for c2 was built with in_name "b_up"
        c2_pre = run_conv(up2, "c2", "c2_pre_add", False)
        d2_p = self.act_params["d2"]
        d2, _ = add_requant(c2_pre, self.act_params["c2_pre_add"].scale, self.act_params["c2_pre_add"].zp,
                            e2, self.act_params["e2"].scale, self.act_params["e2"].zp,
                            d2_p.scale, d2_p.zp, self.bits_a)
        d2 = apply_relu_int(d2, d2_p.scale, d2_p.zp, self.bits_a)

        up1 = nearest_upsample_x2_int(d2)
        c1_pre = run_conv(up1, "c1", "c1_pre_add", False)
        d1_p = self.act_params["d1"]
        d1, _ = add_requant(c1_pre, self.act_params["c1_pre_add"].scale, self.act_params["c1_pre_add"].zp,
                            e1, self.act_params["e1"].scale, self.act_params["e1"].zp,
                            d1_p.scale, d1_p.zp, self.bits_a)
        d1 = apply_relu_int(d1, d1_p.scale, d1_p.zp, self.bits_a)

        up0 = nearest_upsample_x2_int(d1)
        c0_pre = run_conv(up0, "c0", "c0_pre_add", False)
        d0_p = self.act_params["d0"]
        d0, _ = add_requant(c0_pre, self.act_params["c0_pre_add"].scale, self.act_params["c0_pre_add"].zp,
                            e0, self.act_params["e0"].scale, self.act_params["e0"].zp,
                            d0_p.scale, d0_p.zp, self.bits_a)
        d0 = apply_relu_int(d0, d0_p.scale, d0_p.zp, self.bits_a)

        r_q = run_conv(d0, "out", "out", False)
        out_p = self.act_params["out"]
        r = dequantize(r_q, out_p.scale, out_p.zp)  # (B,1,1,1200)
        return r[:, 0, 0, :].astype(np.float64)

    def _get_skip(self, name, locals_dict):
        raise NotImplementedError
