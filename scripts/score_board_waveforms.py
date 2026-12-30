#!/usr/bin/env python3
"""Independent scoring of saved board waveforms for 40-dev and sel32.

Aligned with host source/metrics.py:
  ImSNR = SNR_out - SNR_in = 10*log10(sum((x-s)^2)/sum((y-s)^2)) per window, then mean.
  Neg-gain: ImSNR < 0.
  Peaks: NeuroKit2 0.2.12, ecg_clean(method=neurokit) then ecg_peaks(..., correct_artifacts=False);
         Hungarian match within tol=18.
"""
from __future__ import annotations
import json, hashlib, sys
from pathlib import Path
import numpy as np
import neurokit2 as nk
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import cosine_similarity

WD = Path(__file__).resolve().parents[1]
FS = 360.0
TOL_PEAK = 18
METRIC_BATCH = 50
OUT = WD / "results"
OUT.mkdir(exist_ok=True)

HOST_ANCHORS = {
    "dev40": {"ImSNR_mean_dB": 14.290237, "neg_ImSNR_windows": 0},
    "sel32": {"ImSNR_mean_dB": 12.794662, "neg_ImSNR_windows": 7, "F1": 0.829761},
}

def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(a).tobytes(order="C")).hexdigest()

def SNR(clean, other):
    N = np.sum(np.square(clean), axis=1)
    D = np.sum(np.square(other - clean), axis=1)
    return 10 * np.log10(N / np.maximum(D, 1e-30))

def PRD_batch_mean(y, y_pred):
    batch_mean = np.mean(y)
    N = np.sum(np.square(y_pred - y), axis=1)
    D = np.sum(np.square(y_pred - batch_mean), axis=1)
    return np.sqrt(N / np.maximum(D, 1e-30)) * 100

def author_metrics(x, s, y, batch_size=METRIC_BATCH):
    x = np.asarray(x, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    N = s.shape[0]
    ssd = np.empty(N); mad = np.empty(N); prd = np.empty(N)
    cos = np.empty(N); snr_in = np.empty(N); snr_out = np.empty(N); imsnr = np.empty(N)
    for start in range(0, N, batch_size):
        sl = slice(start, min(start + batch_size, N))
        c = s[sl]; n = x[sl]; p = y[sl]
        ssd[sl] = np.sum(np.square(c - p), axis=1)
        mad[sl] = np.max(np.abs(c - p), axis=1)
        prd[sl] = PRD_batch_mean(c, p)
        for i, idx in enumerate(range(sl.start, sl.stop)):
            cos[idx] = cosine_similarity(c[i].reshape(1, -1), p[i].reshape(1, -1))[0, 0]
        snr_in[sl] = SNR(c, n)
        snr_out[sl] = SNR(c, p)
        imsnr[sl] = snr_out[sl] - snr_in[sl]
    return {
        "SSD_mean": float(np.mean(ssd)),
        "MAD_mean": float(np.mean(mad)),
        "PRD_batch_pct": float(np.mean(prd)),
        "CosSim_mean": float(np.mean(cos)),
        "SNR_in_mean_dB": float(np.mean(snr_in)),
        "SNR_out_mean_dB": float(np.mean(snr_out)),
        "ImSNR_mean_dB": float(np.mean(imsnr)),
        "ImSNR_std_dB": float(np.std(imsnr)),
        "ImSNR_min_dB": float(np.min(imsnr)),
        "neg_ImSNR_windows": int(np.sum(imsnr < 0)),
        "y_finite": bool(np.isfinite(y).all()),
        "n_windows": int(N),
        "imsnr_definition": "SNR_out-SNR_in = 10*log10(sum((x-s)^2)/sum((y-s)^2)) per window, then mean",
    }

def detect_peaks(sig):
    try:
        cleaned = nk.ecg_clean(sig.astype(np.float64), sampling_rate=FS, method="neurokit")
        peaks = nk.ecg_peaks(
            cleaned, sampling_rate=FS, method="neurokit", correct_artifacts=False
        )[1]["ECG_R_Peaks"]
        return np.asarray(peaks, dtype=np.int64), 0, ""
    except Exception as e:
        return np.array([], dtype=np.int64), 1, repr(e)

def match_peaks(ref, out, tol=TOL_PEAK):
    ref = np.asarray(ref, dtype=np.int64)
    out = np.asarray(out, dtype=np.int64)
    if len(ref) == 0 and len(out) == 0:
        return 0, 0, 0, 0, 0
    if len(ref) == 0:
        return 0, len(out), 0, 0, 0
    if len(out) == 0:
        return 0, 0, len(ref), 0, 0
    dist = np.abs(ref[:, None] - out[None, :])
    cost = np.where(dist <= tol, dist.astype(np.float64), 1_000_000.0)
    ri, oi = linear_sum_assignment(cost)
    matched = [int(dist[r_i, o_i]) for r_i, o_i in zip(ri, oi) if dist[r_i, o_i] <= tol]
    tp = len(matched)
    return tp, len(out) - tp, len(ref) - tp, int(sum(matched)), tp

def peak_metrics(y, s):
    TP = FP = FN = 0
    err_sum = 0
    err_n = 0
    empty = 0
    equal_count = 0
    anomalies = 0
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    for i in range(y.shape[0]):
        pr, sr, _ = detect_peaks(s[i])
        pd, so, _ = detect_peaks(y[i])
        if sr or so:
            anomalies += 1
        if len(pd) == 0:
            empty += 1
        tp, fp, fn, abs_sum, mc = match_peaks(pr, pd)
        TP += tp; FP += fp; FN += fn
        err_sum += abs_sum; err_n += mc
        if len(pr) == len(pd):
            equal_count += 1
    prec = TP / (TP + FP + 1e-30)
    rec = TP / (TP + FN + 1e-30)
    f1 = 2 * prec * rec / (prec + rec + 1e-30)
    mae_ms = float(err_sum / max(err_n, 1) * 1000.0 / FS) if err_n else None
    return {
        "F1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "TP": int(TP), "FP": int(FP), "FN": int(FN),
        "localization_MAE_ms": mae_ms,
        "beat_count_agreement_frac": float(equal_count / y.shape[0]),
        "empty_det_peaks_windows": int(empty),
        "anomalies_n": int(anomalies),
        "tol_samples": TOL_PEAK,
        "neurokit2_version": getattr(nk, "__version__", "unknown"),
        "peak_pipeline": "ecg_clean(neurokit)+ecg_peaks(neurokit,correct_artifacts=False)+hungarian tol=18",
    }

def score_set(name, x, s, board_y, host_pred=None, board_in=None, board_out=None, host_in=None, host_out=None):
    out = {"name": name}
    out["board_y_sha256"] = sha(np.asarray(board_y, dtype=np.float32))
    out["clean_y_sha256"] = sha(np.asarray(s, dtype=np.float32))
    out["noisy_x_sha256"] = sha(np.asarray(x, dtype=np.float32))
    m = author_metrics(x, s, board_y)
    m.update(peak_metrics(board_y, s))
    out["vs_clean"] = m
    if host_pred is not None:
        diff = board_y.astype(np.float64) - host_pred.astype(np.float64)
        host_m = author_metrics(x, s, host_pred)
        host_peaks = peak_metrics(host_pred, s)
        out["vs_host_pred"] = {
            "host_pred_sha256": sha(np.asarray(host_pred, dtype=np.float32)),
            "max_abs_mV": float(np.max(np.abs(diff))),
            "mean_max_abs_mV": float(np.mean(np.max(np.abs(diff), axis=1))),
            "rms_max_mV": float(np.max(np.sqrt(np.mean(diff ** 2, axis=1)))),
            "exact_windows": int(np.sum(np.max(np.abs(diff), axis=1) == 0)),
            "host_ImSNR_mean_dB": host_m["ImSNR_mean_dB"],
            "host_neg_ImSNR_windows": host_m["neg_ImSNR_windows"],
            "host_F1": host_peaks["F1"],
        }
        out["host_vs_clean"] = {
            **host_m,
            **{k: host_peaks[k] for k in ("F1", "precision", "recall", "TP", "FP", "FN", "localization_MAE_ms")},
        }
    if board_in is not None and host_in is not None:
        out["in_codes"] = {
            "board_sha256": sha(np.asarray(board_in)),
            "host_sha256": sha(np.asarray(host_in)),
            "diff_total": int((np.asarray(board_in) != np.asarray(host_in)).sum()),
            "identical": bool(np.array_equal(board_in, host_in)),
        }
    if board_out is not None and host_out is not None:
        out["out_codes"] = {
            "board_sha256": sha(np.asarray(board_out)),
            "host_sha256": sha(np.asarray(host_out)),
            "diff_total": int((np.asarray(board_out) != np.asarray(host_out)).sum()),
            "identical": bool(np.array_equal(board_out, host_out)),
        }
    return out

def check_anchors(host_metrics, expect):
    detail = {}
    ok = True
    for k, v in expect.items():
        got = host_metrics.get(k)
        if isinstance(v, float):
            match = got is not None and abs(float(got) - v) < 1e-5
        else:
            match = got == v
        detail[k] = {"expected": v, "got": got, "match": bool(match)}
        ok = ok and bool(match)
    return ok, detail

def main():

    nk_ver = getattr(nk, "__version__", "unknown")

    x40 = np.load(WD / "data/X40_fp32.npy")
    s40 = np.load(WD / "data/y40_fp32.npy")
    host40 = np.load(WD / "data/pred40_host.npy")
    host40_m = author_metrics(x40, s40, host40)
    host40_p = peak_metrics(host40, s40)
    ok40, d40 = check_anchors({**host40_m, **host40_p}, HOST_ANCHORS["dev40"])

    x358 = np.load(WD / "data/sel32/X_sel32.npy")
    s358 = np.load(WD / "data/sel32/y_sel32.npy")
    host358 = np.load(WD / "data/sel32/pred_host_sel32.npy")
    host358_m = author_metrics(x358, s358, host358)
    host358_p = peak_metrics(host358, s358)
    ok358, d358 = check_anchors({**host358_m, **host358_p}, HOST_ANCHORS["sel32"])

    anchor_check = {
        "neurokit2_version": nk_ver,
        "dev40_host": d40,
        "dev40_host_pass": ok40,
        "sel32_host": d358,
        "sel32_host_pass": ok358,
        "all_pass": bool(ok40 and ok358),
    }
    (OUT / "host_anchor_check.json").write_text(json.dumps(anchor_check, indent=2) + "\n")
    print("ANCHOR_CHECK", json.dumps(anchor_check, indent=2), flush=True)
    if not anchor_check["all_pass"]:
        raise SystemExit("host anchors did not match after scoring fix")

    board40_y = np.load(WD / "consistency/board_modeB_y.npy")
    board40_in = np.load(WD / "consistency/board_modeB_in_codes.npy")
    board40_out = np.load(WD / "consistency/board_modeB_out_codes.npy")
    host40_in = np.load(WD / "data/in40_codes.npy")
    host40_out = np.load(WD / "data/out40_deploy_codes.npy")
    s40_board = score_set("dev40", x40, s40, board40_y, host40, board40_in, board40_out, host40_in, host40_out)
    s40_board["reverify_wave_maxabs_max"] = float(
        np.max(np.abs(board40_y.astype(np.float64) - host40.astype(np.float64)))
    )

    out = {
        "neurokit2_version": nk_ver,
        "imsnr_definition": "SNR_out-SNR_in = 10*log10(sum((x-s)^2)/sum((y-s)^2)) per window, then mean; neg-gain=ImSNR<0",
        "host_anchor_check": anchor_check,
        "dev40": s40_board,
        "note": "Host-offline scoring of board-exported waveforms. No 5012 replay. No power.",
    }

    y_path = WD / "sel32_replay/board_y.npy"
    summary_path = WD / "sel32_replay/summary.json"
    if y_path.exists() and summary_path.exists():
        board_y = np.load(y_path)
        board_in = np.load(WD / "sel32_replay/board_in_codes.npy")
        board_out = np.load(WD / "sel32_replay/board_out_codes.npy")
        host_in = np.load(WD / "data/sel32/in_codes_sel32.npy")
        host_out = np.load(WD / "data/sel32/out_codes_sel32.npy")
        assert board_y.shape == (358, 3600)
        s_sel = score_set("sel32", x358, s358, board_y, host358, board_in, board_out, host_in, host_out)
        proc = np.fromfile(WD / "sel32_replay/board_proc_us.u32", dtype="<u4")
        s_sel["board_proc_us"] = {
            "n": int(proc.size),
            "mean_ms": float(proc.mean() / 1000.0),
            "p95_ms": float(np.percentile(proc, 95) / 1000.0),
            "max_ms": float(proc.max() / 1000.0),
            "min_ms": float(proc.min() / 1000.0),
        }
        s_sel["capture_summary"] = json.loads(summary_path.read_text())
        out["sel32"] = s_sel
    else:
        out["sel32"] = {"status": "pending_capture"}

    (OUT / "board_scores.json").write_text(json.dumps(out, indent=2) + "\n")
    brief = {
        "neurokit2_version": nk_ver,
        "anchor_pass": True,
        "dev40_board_ImSNR": s40_board["vs_clean"]["ImSNR_mean_dB"],
        "dev40_board_neg": s40_board["vs_clean"]["neg_ImSNR_windows"],
        "dev40_board_F1": s40_board["vs_clean"]["F1"],
        "dev40_host_ImSNR": s40_board["vs_host_pred"]["host_ImSNR_mean_dB"],
        "dev40_wave_maxabs": s40_board["reverify_wave_maxabs_max"],
        "dev40_in_identical": s40_board["in_codes"]["identical"],
        "dev40_out_identical": s40_board["out_codes"]["identical"],
        "sel32_status": out["sel32"].get("status", "scored"),
    }
    if "vs_clean" in out.get("sel32", {}):
        brief.update({
            "sel32_board_ImSNR": out["sel32"]["vs_clean"]["ImSNR_mean_dB"],
            "sel32_board_neg": out["sel32"]["vs_clean"]["neg_ImSNR_windows"],
            "sel32_board_F1": out["sel32"]["vs_clean"]["F1"],
            "sel32_host_ImSNR": out["sel32"]["vs_host_pred"]["host_ImSNR_mean_dB"],
            "sel32_host_F1": out["sel32"]["vs_host_pred"]["host_F1"],
            "sel32_host_neg": out["sel32"]["vs_host_pred"]["host_neg_ImSNR_windows"],
            "sel32_in_identical": out["sel32"]["in_codes"]["identical"],
            "sel32_out_identical": out["sel32"]["out_codes"]["identical"],
            "sel32_vs_host_maxabs": out["sel32"]["vs_host_pred"]["max_abs_mV"],
            "sel32_completed": out["sel32"]["capture_summary"].get("completed"),
        })
    print("BRIEF", json.dumps(brief, indent=2), flush=True)

if __name__ == "__main__":
    main()
