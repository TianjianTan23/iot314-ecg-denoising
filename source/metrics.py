# -*- coding: utf-8 -*-
"""Author five metrics, peak consistency, FFT band residuals."""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import cosine_similarity
import neurokit2 as nk
from common import TOL_PEAK, METRIC_BATCH

def SSD(y, y_pred):
    return np.sum(np.square(y - y_pred), axis=1)

def MAD(y, y_pred):
    return np.max(np.abs(y - y_pred), axis=1)

def PRD_batch_mean(y, y_pred):
    """Author PRD: denominator uses batch-wide mean of all clean reference samples."""
    batch_mean = np.mean(y)
    N = np.sum(np.square(y_pred - y), axis=1)
    D = np.sum(np.square(y_pred - batch_mean), axis=1)
    return np.sqrt(N / D) * 100

def COS_SIM(y, y_pred):
    y2 = np.asarray(y).reshape(len(y), -1)
    yp = np.asarray(y_pred).reshape(len(y_pred), -1)
    out = []
    for i in range(len(y2)):
        out.append(cosine_similarity(y2[i].reshape(1, -1), yp[i].reshape(1, -1))[0, 0])
    return np.asarray(out, dtype=np.float64)

def SNR(y_clean, y_other):
    N = np.sum(np.square(y_clean), axis=1)
    D = np.sum(np.square(y_other - y_clean), axis=1)
    return 10 * np.log10(N / np.maximum(D, 1e-30))

def SNR_improvement(y_in, y_out, y_clean):
    return SNR(y_clean, y_out) - SNR(y_clean, y_in)

def author_metrics_batched(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray,
                           batch_size: int = METRIC_BATCH) -> Dict[str, np.ndarray]:
    """Compute per-window author metrics with batch-wise PRD mean.
    Last incomplete batch is kept (validation tail 30).
    """
    N = clean.shape[0]
    ssd = np.empty(N); mad = np.empty(N); prd = np.empty(N)
    cos = np.empty(N); snr_in = np.empty(N); snr_out = np.empty(N); imsnr = np.empty(N)
    for start in range(0, N, batch_size):
        sl = slice(start, min(start + batch_size, N))
        c = clean[sl]; n = noisy[sl]; p = pred[sl]
        ssd[sl] = SSD(c, p).reshape(-1)
        mad[sl] = MAD(c, p).reshape(-1)
        prd[sl] = PRD_batch_mean(c, p).reshape(-1)
        cos[sl] = COS_SIM(c, p)
        snr_in[sl] = SNR(c, n).reshape(-1)
        snr_out[sl] = SNR(c, p).reshape(-1)
        imsnr[sl] = snr_out[sl] - snr_in[sl]
    return {
        "SSD": ssd, "MAD": mad, "PRD": prd, "CosSim": cos,
        "SNR_in": snr_in, "SNR_out": snr_out, "ImSNR": imsnr,
    }

def detect_peaks(x: np.ndarray) -> Tuple[np.ndarray, int, str]:
    """Return peaks, status(0=ok), message. status 1 = detection anomaly."""
    try:
        cleaned = nk.ecg_clean(x.astype(np.float64), sampling_rate=360, method="neurokit")
        peaks = nk.ecg_peaks(
            cleaned, sampling_rate=360, method="neurokit", correct_artifacts=False
        )[1]["ECG_R_Peaks"]
        peaks = np.asarray(peaks, dtype=np.int64)
        return peaks, 0, ""
    except Exception as e:
        return np.array([], dtype=np.int64), 1, repr(e)

def match_peaks(ref: np.ndarray, out: np.ndarray, tol: int = TOL_PEAK):
    """Maximize one-to-one matches within tol, then minimize total abs error.
    Returns tp, fp, fn, matched_abs_sum, matched_count.
    """
    ref = np.asarray(ref, dtype=np.int64)
    out = np.asarray(out, dtype=np.int64)
    if len(ref) == 0 and len(out) == 0:
        return 0, 0, 0, 0, 0
    if len(ref) == 0:
        return 0, len(out), 0, 0, 0
    if len(out) == 0:
        return 0, 0, len(ref), 0, 0
    dist = np.abs(ref[:, None].astype(np.int64) - out[None, :].astype(np.int64))
    cost = np.where(dist <= tol, dist.astype(np.float64), 1_000_000.0)
    ri, oi = linear_sum_assignment(cost)
    matched = []
    for r_i, o_i in zip(ri, oi):
        if dist[r_i, o_i] <= tol:
            matched.append(int(dist[r_i, o_i]))
    tp = len(matched)
    fp = len(out) - tp
    fn = len(ref) - tp
    return tp, fp, fn, int(sum(matched)), tp

def classify_peak_window(n_ref: int, n_out: int, status_ref: int, status_out: int) -> str:
    if status_ref or status_out:
        return "anomaly"
    if n_ref > 0 and n_out > 0:
        return "both_peaks"
    if n_ref == 0 and n_out == 0:
        return "both_empty"
    if n_ref == 0 and n_out > 0:
        return "ref_empty_only"
    return "out_empty_only"

def fft_band_residuals(clean: np.ndarray, noisy: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Hann-windowed 3600-pt FFT residual energy in bands. Mean over windows."""
    bands = [(0, 0.5), (0.5, 5), (5, 40), (40, 60), (60, 180)]
    N = clean.shape[-1]
    freqs = np.fft.rfftfreq(N, d=1.0 / 360)
    w = np.hanning(N)
    def band_energy(sig):
        # residual vs clean
        X = np.fft.rfft((sig - clean) * w[None, :], axis=-1)
        E = (np.abs(X) ** 2)
        # account for onesided: double non-dc non-nyquist optional; keep consistent raw
        out = {}
        for lo, hi in bands:
            m = (freqs >= lo) & (freqs < hi if hi < 180 else freqs <= hi)
            out[f"{lo}_{hi}"] = float(E[:, m].sum(axis=-1).mean())
        return out
    return {
        "noisy_residual": band_energy(noisy),
        "pred_residual": band_energy(pred),
    }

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
