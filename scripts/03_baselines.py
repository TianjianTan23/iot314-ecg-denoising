# -*- coding: utf-8 -*-
"""Traditional baselines on validation set only: Raw, Butterworth, Wiener, r=0 multirate."""
from __future__ import annotations
import sys, csv, json
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, firwin
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from common import DEV_RECORDS, save_json, sha_arr, METRIC_BATCH, SAMPLES, N_VAL
from frontend import load_or_make_fir, full_pipeline_np
from metrics import (
    author_metrics_batched, detect_peaks, match_peaks, classify_peak_window,
    noise_bin_lambda, fft_band_residuals,
)

def butterworth(x: np.ndarray) -> np.ndarray:
    sos = butter(2, [0.5, 40], btype="band", fs=360, output="sos")
    # sosfiltfilt odd pad, padlen=15
    out = np.empty_like(x, dtype=np.float64)
    for i in range(x.shape[0]):
        out[i] = sosfiltfilt(sos, x[i].astype(np.float64), padtype="odd", padlen=15)
    return out

def wiener_from_fit(X_fit, y_fit, X_val) -> np.ndarray:
    """Fit Wiener gain on fit zone only; apply to val."""
    Nfft = 4096
    tap = 511
    w = np.hanning(SAMPLES)
    Ss = np.zeros(Nfft // 2 + 1, dtype=np.float64)
    Sn = np.zeros(Nfft // 2 + 1, dtype=np.float64)
    n = X_fit.shape[0]
    # accumulate periodograms
    for i in range(n):
        s = y_fit[i].astype(np.float64) * w
        d = (X_fit[i].astype(np.float64) - y_fit[i].astype(np.float64)) * w
        Ss += np.abs(np.fft.rfft(s, n=Nfft)) ** 2
        Sn += np.abs(np.fft.rfft(d, n=Nfft)) ** 2
    Ss /= n
    Sn /= n
    eps = 1e-8 * np.max(Ss + Sn)
    G = Ss / (Ss + Sn + eps)
    # impulse response: irfft of G, zero-delay center, 511 taps, Hann
    g_time = np.fft.irfft(G, n=Nfft)
    # center at 0
    g_time = np.roll(g_time, Nfft // 2)
    center = Nfft // 2
    half = tap // 2
    h = g_time[center - half: center + half + 1].copy()
    h *= np.hanning(tap)
    # apply symmetric pad + centered conv on val
    out = np.empty((X_val.shape[0], SAMPLES), dtype=np.float64)
    pad = half
    for i in range(X_val.shape[0]):
        xp = np.pad(X_val[i].astype(np.float64), (pad, pad), mode="symmetric")
        out[i] = np.convolve(xp, h, mode="valid")
    return out, h, G

def evaluate_method(name, clean, noisy, pred, records, lambdas, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    m = author_metrics_batched(clean, noisy, pred, METRIC_BATCH)
    # peaks
    rows = []
    tp=fp=fn=0
    both_empty=ref_empty=out_empty=both_peaks=anomaly=0
    equal_count=0
    equal_excl_both_empty=0
    denom_excl=0
    abs_err_sum=0
    match_count=0
    for i in range(len(clean)):
        pr, sr, mr = detect_peaks(clean[i])
        po, so, mo = detect_peaks(pred[i])
        cls = classify_peak_window(len(pr), len(po), sr, so)
        if cls == "anomaly":
            anomaly += 1
            tpi=fpi=fni=0; abss=0; mc=0
        else:
            if cls == "both_empty":
                both_empty += 1
            elif cls == "ref_empty_only":
                ref_empty += 1
            elif cls == "out_empty_only":
                out_empty += 1
            else:
                both_peaks += 1
            tpi, fpi, fni, abss, mc = match_peaks(pr, po)
            # empty-side rules already in match_peaks
            tp += tpi; fp += fpi; fn += fni
            abs_err_sum += abss; match_count += mc
            if len(pr) == len(po):
                equal_count += 1
            if not (len(pr) == 0 and len(po) == 0):
                denom_excl += 1
                if len(pr) == len(po):
                    equal_excl_both_empty += 1
        rows.append({
            "val_index": i, "record": records[i], "lambda": float(lambdas[i]),
            "noise_bin": noise_bin_lambda(float(lambdas[i])),
            "SSD": float(m["SSD"][i]), "MAD": float(m["MAD"][i]), "PRD": float(m["PRD"][i]),
            "CosSim": float(m["CosSim"][i]), "SNR_in": float(m["SNR_in"][i]),
            "SNR_out": float(m["SNR_out"][i]), "ImSNR": float(m["ImSNR"][i]),
            "n_ref": int(len(pr)), "n_out": int(len(po)),
            "TP": int(tpi), "FP": int(fpi), "FN": int(fni),
            "matched_abs_sum": int(abss), "class": cls,
            "status_ref": int(sr), "status_out": int(so),
            "msg_ref": mr, "msg_out": mo,
        })
    # per-record ImSNR equal weight
    rec_im = {}
    for rid in DEV_RECORDS:
        idx = [i for i,r in enumerate(records) if r == rid]
        rec_im[rid] = float(np.mean(m["ImSNR"][idx]))
    mean_imsnr_eq = float(np.mean(list(rec_im.values())))
    f1 = (2*tp/(2*tp+fp+fn)) if (2*tp+fp+fn) > 0 else float("nan")
    mae_samples = (abs_err_sum / match_count) if match_count > 0 else float("nan")
    mae_ms = mae_samples / 360.0 * 1000.0 if match_count > 0 else float("nan")
    summary = {
        "method": name,
        "n": len(clean),
        "mean_ImSNR_window": float(np.mean(m["ImSNR"])),
        "mean_ImSNR_record_equal": mean_imsnr_eq,
        "per_record_ImSNR": rec_im,
        "SSD_mean": float(np.mean(m["SSD"])),
        "MAD_mean": float(np.mean(m["MAD"])),
        "PRD_mean": float(np.mean(m["PRD"])),
        "CosSim_mean": float(np.mean(m["CosSim"])),
        "TP": tp, "FP": fp, "FN": fn, "F1": f1,
        "peak_MAE_ms": mae_ms,
        "equal_count_frac": equal_count / N_VAL,
        "equal_count": equal_count,
        "both_empty": both_empty, "ref_empty_only": ref_empty,
        "out_empty_only": out_empty, "both_peaks": both_peaks, "anomaly": anomaly,
        "equal_excl_both_empty_num": equal_excl_both_empty,
        "equal_excl_both_empty_den": denom_excl,
        "equal_excl_both_empty_frac": (equal_excl_both_empty/denom_excl) if denom_excl else None,
        "both_empty_contrib_to_main": both_empty / N_VAL,
        "neg_ImSNR_rate": float(np.mean(m["ImSNR"] < 0)),
        "valid_class_sum": both_empty+ref_empty+out_empty+both_peaks+anomaly,
    }
    # noise bins
    bins = {}
    for bname in ["[0.2,0.6)", "[0.6,1.0)", "[1.0,1.5)", "[1.5,2.0]"]:
        idx = [i for i,row in enumerate(rows) if row["noise_bin"] == bname]
        bins[bname] = {
            "n": len(idx),
            "ImSNR_mean": float(np.mean(m["ImSNR"][idx])) if idx else None,
        }
    summary["noise_bins"] = bins
    bands = fft_band_residuals(clean.astype(np.float64), noisy.astype(np.float64), pred.astype(np.float64))
    summary["fft_bands"] = bands

    with (out_dir / f"{name}_per_window.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    save_json(out_dir / f"{name}_summary.json", summary)
    np.save(out_dir / f"{name}_pred.npy", np.ascontiguousarray(pred.astype(np.float32)))
    return summary

def main(root: Path):
    root = Path(root)
    out = root / "results" / "baselines"
    X_val = np.load(root / "data/X_val.npy")
    y_val = np.load(root / "data/y_val.npy")
    X_fit = np.load(root / "data/X_fit.npy")
    y_fit = np.load(root / "data/y_fit.npy")
    rnd_val = np.load(root / "data/rnd_val.npy")
    import csv as _csv
    records = []
    with (root / "data/val_index.csv").open() as f:
        for row in _csv.DictReader(f):
            records.append(row["record"])
    assert len(records) == N_VAL
    h = load_or_make_fir(root / "data/ref/fir_coeffs_fp32.npy")

    summaries = {}
    print("Raw...", flush=True)
    summaries["Raw"] = evaluate_method("Raw", y_val, X_val, X_val.copy(), records, rnd_val, out)

    print("Butterworth...", flush=True)
    bw = butterworth(X_val)
    summaries["Butterworth"] = evaluate_method("Butterworth", y_val, X_val, bw, records, rnd_val, out)

    print("Wiener...", flush=True)
    wout, wh, WG = wiener_from_fit(X_fit, y_fit, X_val)
    np.save(out / "wiener_taps.npy", wh.astype(np.float64))
    summaries["Wiener"] = evaluate_method("Wiener", y_val, X_val, wout, records, rnd_val, out)

    print("Multirate_r0...", flush=True)
    mr, _, _, _ = full_pipeline_np(X_val.astype(np.float64), h, r=None)
    summaries["Multirate_r0"] = evaluate_method("Multirate_r0", y_val, X_val, mr, records, rnd_val, out)

    save_json(out / "all_baselines_summary.json", summaries)
    print("BASELINES DONE", flush=True)
    for k,v in summaries.items():
        print(k, "ImSNR_eq", v["mean_ImSNR_record_equal"], "F1", v["F1"], "empty", v["both_empty"], v["anomaly"])

if __name__ == "__main__":
    main(Path(sys.argv[1]))
