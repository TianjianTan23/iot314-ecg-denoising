# -*- coding: utf-8 -*-
"""After lock: verify lock, first-read REF, run seven methods, score, peaks, bins, FFT."""
from __future__ import annotations
import csv, json, sys, time, hashlib
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "source"))
from step5_paths import (
    EXPECTED, TFCDIFF_EXPECTED, RAW_SNR_IN, N_TEST,
    WINDOWS_PER_RECORD, N_RECORDS, METRIC_BATCH, PARAM_LIGHT, PARAM_TFCDIFF,
)
from common import sha_arr, sha_file, save_json, BATCH, EXPECTED_PARAMS
from frontend import load_or_make_fir, frontend_features_np, reconstruct_from_detail_np
from pipeline import DenoisePipeline
from metrics import (
    author_metrics_batched, detect_peaks, match_peaks, classify_peak_window,
    fft_band_residuals, noise_bin_lambda,
)


def now_local():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(msg):
    line = f"[{now_local()}] {msg}"
    print(line, flush=True)
    with (WORK / "logs/03_eval.log").open("a") as f:
        f.write(line + "\n")


def features_batch(X, h):
    u, b, v, g = frontend_features_np(X, h)
    g = np.asarray(g, dtype=np.float64).reshape(-1)
    z = np.stack([v / g[:, None], b / g[:, None]], axis=-1).astype(np.float32)
    return z, v, b, g


def apply_wiener(x, taps):
    pad = 255
    t = np.asarray(taps, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    for i in range(x.shape[0]):
        xp = np.pad(x[i].astype(np.float64), (pad, pad), mode="symmetric")
        out[i] = np.convolve(xp, t, mode="valid")
    return out


def apply_butterworth(x):
    sos = butter(2, [0.5, 40], btype="bandpass", fs=360, output="sos")
    out = np.empty_like(x, dtype=np.float64)
    for i in range(x.shape[0]):
        out[i] = sosfiltfilt(sos, x[i].astype(np.float64), padtype="odd", padlen=15)
    return out


def run_fp32(X, h, device="mps"):
    pipe = DenoisePipeline(torch.from_numpy(np.asarray(h, dtype=np.float32)))
    blob = torch.load(WORK / "weights/seed1_B_best.pt", map_location="cpu", weights_only=True)
    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    pipe.cnn.load_state_dict(sd, strict=True)
    pipe.eval().to(device)
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), BATCH):
            xb = torch.from_numpy(X[start:start + BATCH].astype(np.float32)).to(device)
            y, *_ = pipe(xb)
            preds.append(y.detach().cpu().numpy().astype(np.float64))
            if (start // BATCH) % 10 == 0:
                log(f"FP32 {start}/{len(X)}")
    return np.concatenate(preds, axis=0)


def run_multirate_r0(X, h):
    y, v, b, g = None, None, None, None
    # reconstruct from v directly
    u, b, v, g = frontend_features_np(X, h)
    return reconstruct_from_detail_np(v, h)


def run_w8a8(X, h):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    path = WORK / "models/w8a8/cnn_w8a8.tflite"
    it = Interpreter(model_path=str(path), num_threads=1,
                     experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    inn = it.get_input_details()[0]
    outd = it.get_output_details()[0]
    preds = []
    out_codes = []
    in_codes = []
    for i in range(len(X)):
        z, v, b, g = features_batch(X[i:i + 1], h)
        z_nhwc = z[:, None, :, :].astype(np.float32)
        scale, zp = inn["quantization"]
        q = np.clip(np.rint(z_nhwc / scale + zp), -128, 127).astype(np.int8)
        it.set_tensor(inn["index"], q)
        it.invoke()
        o = it.get_tensor(outd["index"]).copy()
        out_codes.append(o.reshape(1, 1200))
        in_codes.append(q.reshape(1, -1))
        oscale, ozp = outd["quantization"]
        r_norm = ((o.astype(np.float64) - ozp) * oscale).reshape(1, 1200)
        r = r_norm * float(g[0])
        y = reconstruct_from_detail_np(v + r, h)
        preds.append(y[0])
        if i % 200 == 0:
            log(f"W8A8 {i}/{len(X)}")
    pred = np.stack(preds, axis=0)
    codes = np.concatenate(out_codes, axis=0).astype(np.int8)
    incodes = np.concatenate(in_codes, axis=0).astype(np.int8)
    meta = {
        "engine": "BUILTIN_REF",
        "num_threads": 1,
        "input_quant": {"scale": float(inn["quantization"][0]), "zp": int(inn["quantization"][1])},
        "output_quant": {"scale": float(outd["quantization"][0]), "zp": int(outd["quantization"][1])},
        "input_shape": [int(x) for x in inn["shape"]],
        "output_shape": [int(x) for x in outd["shape"]],
        "out_code_sha256": sha_arr(codes),
        "in_code_sha256": sha_arr(incodes),
    }
    return pred, codes, incodes, meta


def summarize_metrics(name, clean, noisy, pred, records, lambdas, out_dir: Path, peak_ref, extra=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    m = author_metrics_batched(clean, noisy, pred, batch_size=METRIC_BATCH)
    # FP64 independent recalc note: same path already float64-friendly
    rows = []
    tp = fp = fn = 0
    both_empty = ref_empty = out_empty = both_peaks = anomaly = 0
    equal_count = 0
    abs_err_sum = 0
    match_count = 0
    peak_rows = []
    anomalies = []
    for i in range(len(clean)):
        pr = peak_ref[i]["peaks"]
        sr = peak_ref[i]["status"]
        mr = peak_ref[i]["msg"]
        po, so, mo = detect_peaks(pred[i])
        cls = classify_peak_window(len(pr), len(po), sr, so)
        if cls == "anomaly":
            anomaly += 1
            tpi = fpi = fni = 0
            abss = 0
            anomalies.append({"i": i, "status_ref": sr, "status_out": so, "msg_ref": mr, "msg_out": mo})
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
            tp += tpi
            fp += fpi
            fn += fni
            abs_err_sum += abss
            match_count += mc
            if len(pr) == len(po):
                equal_count += 1
        rows.append({
            "test_index": i,
            "record": records[i],
            "lambda": float(lambdas[i]),
            "noise_bin": noise_bin_lambda(float(lambdas[i])),
            "SSD": float(m["SSD"][i]),
            "MAD": float(m["MAD"][i]),
            "PRD": float(m["PRD"][i]),
            "CosSim": float(m["CosSim"][i]),
            "SNR_in": float(m["SNR_in"][i]),
            "SNR_out": float(m["SNR_out"][i]),
            "ImSNR": float(m["ImSNR"][i]),
            "n_ref": int(len(pr)),
            "n_out": int(len(po)),
            "TP": int(tpi),
            "FP": int(fpi),
            "FN": int(fni),
            "matched_abs_sum": int(abss),
            "class": cls,
            "status_ref": int(sr),
            "status_out": int(so),
        })
        peak_rows.append({
            "test_index": i,
            "ref_peaks": pr.tolist() if hasattr(pr, "tolist") else list(pr),
            "out_peaks": po.tolist(),
            "class": cls,
        })

    uniq = sorted(set(records))
    rec_im = {}
    for rid in uniq:
        idx = [i for i, r in enumerate(records) if r == rid]
        rec_im[rid] = float(np.mean(m["ImSNR"][idx]))
    mean_imsnr_eq = float(np.mean(list(rec_im.values())))
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
    mae_ms = ((abs_err_sum / match_count) / 360.0 * 1000.0) if match_count > 0 else float("nan")
    neg_windows = int(np.sum(m["ImSNR"] < 0))
    class_sum = both_empty + ref_empty + out_empty + both_peaks + anomaly
    equal_excl = equal_count  # includes both_empty already in equal_count when n_ref==n_out==0
    # both-empty are counted in equal_count; also report excluding both-empty
    equal_nonempty_num = sum(1 for r in rows if r["class"] != "both_empty" and r["class"] != "anomaly" and r["n_ref"] == r["n_out"])
    equal_nonempty_den = sum(1 for r in rows if r["class"] != "both_empty" and r["class"] != "anomaly")

    summary = {
        "method": name,
        "n": len(clean),
        "dtype_saved": str(pred.dtype),
        "mean_SSD": float(np.mean(m["SSD"])),
        "std_SSD": float(np.std(m["SSD"], ddof=0)),
        "mean_MAD": float(np.mean(m["MAD"])),
        "std_MAD": float(np.std(m["MAD"], ddof=0)),
        "mean_PRD": float(np.mean(m["PRD"])),
        "std_PRD": float(np.std(m["PRD"], ddof=0)),
        "mean_CosSim": float(np.mean(m["CosSim"])),
        "std_CosSim": float(np.std(m["CosSim"], ddof=0)),
        "mean_ImSNR_window": float(np.mean(m["ImSNR"])),
        "std_ImSNR_window": float(np.std(m["ImSNR"], ddof=0)),
        "mean_ImSNR_record_equal": mean_imsnr_eq,
        "mean_SNR_in": float(np.mean(m["SNR_in"])),
        "mean_SNR_out": float(np.mean(m["SNR_out"])),
        "per_record_ImSNR": rec_im,
        "TP": tp, "FP": fp, "FN": fn, "F1": f1, "peak_MAE_ms": mae_ms,
        "equal_count": equal_count,
        "equal_count_frac": equal_count / len(clean),
        "equal_nonempty_num": equal_nonempty_num,
        "equal_nonempty_den": equal_nonempty_den,
        "both_empty": both_empty, "ref_empty_only": ref_empty, "out_empty_only": out_empty,
        "both_peaks": both_peaks, "anomaly": anomaly, "class_sum": class_sum,
        "neg_ImSNR_windows": neg_windows,
        "neg_ImSNR_rate": float(neg_windows / len(clean)),
        "fft_bands": fft_band_residuals(clean.astype(np.float64), noisy.astype(np.float64), pred.astype(np.float64)),
        "pred_sha256": sha_arr(np.ascontiguousarray(pred.astype(np.float32))),
    }
    if extra:
        summary.update(extra)

    with (out_dir / f"{name}_per_window.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (out_dir / f"{name}_per_record.csv").open("w", newline="") as f:
        fields = ["record", "n", "ImSNR_mean", "SSD_mean", "MAD_mean", "PRD_mean", "CosSim_mean", "TP", "FP", "FN"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rid in uniq:
            sub = [row for row in rows if row["record"] == rid]
            w.writerow({
                "record": rid, "n": len(sub),
                "ImSNR_mean": float(np.mean([r["ImSNR"] for r in sub])),
                "SSD_mean": float(np.mean([r["SSD"] for r in sub])),
                "MAD_mean": float(np.mean([r["MAD"] for r in sub])),
                "PRD_mean": float(np.mean([r["PRD"] for r in sub])),
                "CosSim_mean": float(np.mean([r["CosSim"] for r in sub])),
                "TP": sum(r["TP"] for r in sub), "FP": sum(r["FP"] for r in sub), "FN": sum(r["FN"] for r in sub),
            })
    save_json(out_dir / f"{name}_summary.json", summary)
    save_json(WORK / "peaks" / f"{name}_peak_indices.json", peak_rows)
    if anomalies:
        save_json(out_dir / f"{name}_peak_anomalies.json", anomalies)
    np.save(WORK / "waveforms" / f"{name}_pred.npy", np.ascontiguousarray(pred.astype(np.float32)))
    return summary, rows, m


def lambda_bin_tables(method_rows, tfcdiff_rows, out_path):
    bins = ["[0.2,0.6)", "[0.6,1.0)", "[1.0,1.5)", "[1.5,2.0]"]
    # map tfcdiff ImSNR by index
    tmap = {r["test_index"]: r for r in tfcdiff_rows}
    out = {}
    for b in bins:
        sub = [r for r in method_rows if r["noise_bin"] == b]
        tsub = [tmap[r["test_index"]] for r in sub]
        if not sub:
            out[b] = {"n": 0}
            continue
        im = np.array([r["ImSNR"] for r in sub], dtype=np.float64)
        tim = np.array([r["ImSNR"] for r in tsub], dtype=np.float64)
        out[b] = {
            "n": len(sub),
            "mean_SSD": float(np.mean([r["SSD"] for r in sub])),
            "mean_MAD": float(np.mean([r["MAD"] for r in sub])),
            "mean_PRD": float(np.mean([r["PRD"] for r in sub])),
            "mean_CosSim": float(np.mean([r["CosSim"] for r in sub])),
            "mean_ImSNR": float(np.mean(im)),
            "neg_gain_rate": float(np.mean(im < 0)),
            "paired_ImSNR_minus_TFCDiff": float(np.mean(im - tim)),
        }
    save_json(out_path, out)
    return out


def main():
    for folder in ("logs","peaks","waveforms","results","evidence"):
        (WORK/folder).mkdir(exist_ok=True)
    X, y, rnd = [np.load(WORK/"data"/(name+".npy")) for name in ("X_test","y_test","rnd_test")]
    records = [rid for rid in json.loads((WORK/"data/test_order.json").read_text()) for _ in range(358)]
    den = np.load(WORK/"data/tfcdiff_pred.npy")
    if sha_arr(X) != EXPECTED["X_test"] or sha_arr(y) != EXPECTED["y_test"]:
        raise ValueError("Invalid test data")
    if den.shape != X.shape or not np.isfinite(den).all():
        raise ValueError("Invalid TFCDiff reference")
    if sha_file(WORK/"weights/seed1_B_best.pt") != EXPECTED["pt_file"]:
        raise ValueError("Expected the frozen B34 checkpoint")
    if sha_file(WORK/"models/w8a8/cnn_w8a8.tflite") != EXPECTED["tflite_file"]:
        raise ValueError("Expected the frozen B34 graph")
    # Shared clean peaks
    log("Detecting clean reference peaks once ...")
    peak_ref = []
    for i in range(N_TEST):
        pr, sr, mr = detect_peaks(y[i])
        peak_ref.append({"peaks": pr, "status": sr, "msg": mr})
        if i % 500 == 0:
            log(f"clean peaks {i}/{N_TEST}")
    save_json(WORK / "peaks/clean_ref_peaks.json", [
        {"test_index": i, "peaks": peak_ref[i]["peaks"].tolist(), "status": peak_ref[i]["status"], "msg": peak_ref[i]["msg"]}
        for i in range(N_TEST)
    ])

    h = load_or_make_fir(WORK / "data/ref/fir_coeffs_fp32.npy")
    taps = np.load(WORK / "data/wiener_taps_fp64.npy")
    if sha_arr(taps) != EXPECTED["wiener_taps"]:
        raise SystemExit("wiener taps changed")

    methods = {}
    rows_all = {}

    # Raw
    log("=== Raw ===")
    pred = X.astype(np.float64)
    s, rows, m = summarize_metrics("Raw", y.astype(np.float64), X.astype(np.float64), pred, records, rnd, WORK / "results/Raw", peak_ref)
    methods["Raw"] = s
    rows_all["Raw"] = rows
    if abs(s["mean_SNR_in"] - RAW_SNR_IN) > 1e-5:
        save_json(WORK / "evidence/raw_snr_mismatch.json", {"got": s["mean_SNR_in"], "expected": RAW_SNR_IN})
        raise SystemExit("Raw SNR_in mismatch")
    if abs(s["mean_ImSNR_window"]) > 1e-8:
        raise SystemExit("Raw ImSNR should be ~0")

    # Butterworth
    log("=== Butterworth ===")
    t0 = time.time()
    pred = apply_butterworth(X)
    log(f"Butterworth elapsed={time.time()-t0:.1f}s")
    s, rows, m = summarize_metrics("Butterworth", y.astype(np.float64), X.astype(np.float64), pred, records, rnd, WORK / "results/Butterworth", peak_ref,
                                   extra={"raw_dtype": str(pred.dtype)})
    methods["Butterworth"] = s
    rows_all["Butterworth"] = rows

    # Wiener
    log("=== Wiener ===")
    t0 = time.time()
    pred = apply_wiener(X, taps)
    log(f"Wiener elapsed={time.time()-t0:.1f}s")
    s, rows, m = summarize_metrics("Wiener", y.astype(np.float64), X.astype(np.float64), pred, records, rnd, WORK / "results/Wiener", peak_ref)
    methods["Wiener"] = s
    rows_all["Wiener"] = rows

    # Multirate r=0
    log("=== Multirate_r0 ===")
    t0 = time.time()
    pred = run_multirate_r0(X, h)
    log(f"Multirate_r0 elapsed={time.time()-t0:.1f}s")
    s, rows, m = summarize_metrics("Multirate_r0", y.astype(np.float64), X.astype(np.float64), pred, records, rnd, WORK / "results/Multirate_r0", peak_ref)
    methods["Multirate_r0"] = s
    rows_all["Multirate_r0"] = rows

    # TFCDiff-1
    log("=== TFCDiff-1 ===")
    pred = den.astype(np.float64)
    s, rows, m = summarize_metrics("TFCDiff-1", y.astype(np.float64), X.astype(np.float64), pred, records, rnd, WORK / "results/TFCDiff-1", peak_ref,
                                   extra={"source": "data/tfcdiff_pred.npy", "batches": 101})
    methods["TFCDiff-1"] = s
    rows_all["TFCDiff-1"] = rows
    # B FP32
    log("=== B_FP32 ===")
    t0 = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    pred = run_fp32(X, h, device=device)
    log(f"B_FP32 elapsed={time.time()-t0:.1f}s device={device}")
    s, rows, m = summarize_metrics("B_FP32", y.astype(np.float64), X.astype(np.float64), pred, records, rnd, WORK / "results/B_FP32", peak_ref,
                                   extra={"device": device, "batch": BATCH})
    methods["B_FP32"] = s
    rows_all["B_FP32"] = rows
    np.save(WORK / "waveforms/B_FP32_pred.npy", pred.astype(np.float32))

    # B W8A8
    log("=== B_W8A8 ===")
    t0 = time.time()
    pred, codes, incodes, meta8 = run_w8a8(X, h)
    log(f"B_W8A8 elapsed={time.time()-t0:.1f}s")
    np.save(WORK / "data/w8a8_out_codes.npy", codes)
    np.save(WORK / "data/w8a8_in_codes.npy", incodes)
    save_json(WORK / "logs/w8a8_test_litert_meta.json", meta8)
    s, rows, m = summarize_metrics("B_W8A8", y.astype(np.float64), X.astype(np.float64), pred, records, rnd, WORK / "results/B_W8A8", peak_ref,
                                   extra={"litert": meta8, "n_ops_expected": 51})
    methods["B_W8A8"] = s
    rows_all["B_W8A8"] = rows

    # lambda bins for each method vs TFCDiff
    for name, rows in rows_all.items():
        lambda_bin_tables(rows, rows_all["TFCDiff-1"], WORK / "results" / name / f"{name}_lambda_bins.json")

    # FP32 vs INT8 waveform diffs
    fp = np.load(WORK / "waveforms/B_FP32_pred.npy").astype(np.float64)
    w8 = np.load(WORK / "waveforms/B_W8A8_pred.npy").astype(np.float64)
    diff = w8 - fp
    # beat count change
    fp_rows = rows_all["B_FP32"]
    w8_rows = rows_all["B_W8A8"]
    beat_changed = sum(1 for a, b in zip(fp_rows, w8_rows) if a["n_out"] != b["n_out"])
    # neg gain appear/disappear
    fp_neg = {r["test_index"] for r in fp_rows if r["ImSNR"] < 0}
    w8_neg = {r["test_index"] for r in w8_rows if r["ImSNR"] < 0}
    quant_wave = {
        "rms_mV": float(np.sqrt(np.mean(diff ** 2))),
        "max_abs_mV": float(np.max(np.abs(diff))),
        "beat_count_changed_windows": beat_changed,
        "neg_gain_fp32": sorted(fp_neg),
        "neg_gain_w8a8": sorted(w8_neg),
        "neg_gain_new_in_int8": sorted(w8_neg - fp_neg),
        "neg_gain_lost_in_int8": sorted(fp_neg - w8_neg),
        "imsnr_int8_minus_fp32_window_mean": float(np.mean([b["ImSNR"] - a["ImSNR"] for a, b in zip(fp_rows, w8_rows)])),
        "imsnr_int8_minus_fp32_record_equal": methods["B_W8A8"]["mean_ImSNR_record_equal"] - methods["B_FP32"]["mean_ImSNR_record_equal"],
    }
    save_json(WORK / "results/quant_fp32_vs_w8a8.json", quant_wave)

    # worst cases
    worst = {}
    for name, rows in rows_all.items():
        by_rec = {}
        for r in rows:
            by_rec.setdefault(r["record"], []).append(r)
        worst[name] = {
            "worst_windows": sorted(rows, key=lambda r: r["ImSNR"])[:10],
            "worst_record": min(
                ((rid, float(np.mean([x["ImSNR"] for x in lst]))) for rid, lst in by_rec.items()),
                key=lambda t: t[1],
            ),
        }
    # jsonify peaks already lists
    def scrub(o):
        if isinstance(o, dict):
            return {k: scrub(v) for k, v in o.items()}
        if isinstance(o, list):
            return [scrub(v) for v in o]
        if isinstance(o, tuple):
            return [scrub(v) for v in o]
        return o
    save_json(WORK / "results/worst_cases.json", scrub(worst))

    save_json(WORK / "results/all_method_summaries.json", methods)
    log("=== 03 eval complete ===")


if __name__ == "__main__":
    main()
