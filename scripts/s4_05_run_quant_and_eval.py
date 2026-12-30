# -*- coding: utf-8 -*-
"""Run W16A16 / W4A4 integer sims and W8A8 LiteRT on development set; evaluate all groups.
Assumes FP32 reference predictions already in results/fp32/fp32_pred.npy.
"""
from __future__ import annotations
import sys, csv, json, time
from pathlib import Path
import numpy as np
import torch

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "source"))
from common import (
    N_VAL, BATCH, DEV_RECORDS, sha_arr, sha_file, save_json, WEIGHT_STATE_DIGEST,
    INT8_IMSNR_LOSS_TARGET,
)
from frontend import load_or_make_fir, frontend_features_np, reconstruct_from_detail_np
from quant_utils import state_digest_from_sd, noise_bin_lambda
from int_infer import IntCNN
from metrics import (
    author_metrics_batched, detect_peaks, match_peaks, classify_peak_window,
    fft_band_residuals,
)

def evaluate_pred(name, clean, noisy, pred, records, lambdas, out_dir: Path, extra=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    m = author_metrics_batched(clean, noisy, pred)
    rows = []; tp=fp=fn=0
    both_empty=ref_empty=out_empty=both_peaks=anomaly=0
    equal_count=0; abs_err_sum=0; match_count=0
    peak_rows = []
    for i in range(len(clean)):
        pr, sr, mr = detect_peaks(clean[i])
        po, so, mo = detect_peaks(pred[i])
        cls = classify_peak_window(len(pr), len(po), sr, so)
        if cls == "anomaly":
            anomaly += 1; tpi=fpi=fni=0; abss=0
        else:
            if cls == "both_empty": both_empty += 1
            elif cls == "ref_empty_only": ref_empty += 1
            elif cls == "out_empty_only": out_empty += 1
            else: both_peaks += 1
            tpi, fpi, fni, abss, mc = match_peaks(pr, po)
            tp += tpi; fp += fpi; fn += fni
            abs_err_sum += abss; match_count += mc
            if len(pr) == len(po): equal_count += 1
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
        })
        peak_rows.append({"val_index": i, "ref_peaks": pr.tolist(), "out_peaks": po.tolist(), "class": cls})
    rec_im = {rid: float(np.mean(m["ImSNR"][[i for i,r in enumerate(records) if r==rid]])) for rid in DEV_RECORDS}
    mean_imsnr_eq = float(np.mean(list(rec_im.values())))
    f1 = (2*tp/(2*tp+fp+fn)) if (2*tp+fp+fn)>0 else float("nan")
    mae_ms = ((abs_err_sum / match_count) / 360.0 * 1000.0) if match_count>0 else float("nan")
    neg_windows = int(np.sum(m["ImSNR"] < 0))
    summary = {
        "method": name, "n": len(clean),
        "mean_ImSNR_window": float(np.mean(m["ImSNR"])),
        "mean_ImSNR_record_equal": mean_imsnr_eq,
        "std_ImSNR_window": float(np.std(m["ImSNR"], ddof=0)),
        "per_record_ImSNR": rec_im,
        "SSD_mean": float(np.mean(m["SSD"])), "MAD_mean": float(np.mean(m["MAD"])),
        "PRD_mean": float(np.mean(m["PRD"])), "CosSim_mean": float(np.mean(m["CosSim"])),
        "SNR_in_mean": float(np.mean(m["SNR_in"])), "SNR_out_mean": float(np.mean(m["SNR_out"])),
        "TP": tp, "FP": fp, "FN": fn, "F1": f1, "peak_MAE_ms": mae_ms,
        "equal_count": equal_count, "equal_count_frac": equal_count / N_VAL,
        "both_empty": both_empty, "ref_empty_only": ref_empty, "out_empty_only": out_empty,
        "both_peaks": both_peaks, "anomaly": anomaly,
        "neg_ImSNR_windows": neg_windows, "neg_ImSNR_rate": float(neg_windows / N_VAL),
        "fft_bands": fft_band_residuals(clean.astype(np.float64), noisy.astype(np.float64), pred.astype(np.float64)),
    }
    if extra: summary.update(extra)
    with (out_dir / f"{name}_per_window.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with (out_dir / f"{name}_per_record.csv").open("w", newline="") as f:
        fields = ["record","n","ImSNR_mean","SSD_mean","MAD_mean","PRD_mean","CosSim_mean","TP","FP","FN"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for rid in DEV_RECORDS:
            sub = [row for row in rows if row["record"]==rid]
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
    save_json(out_dir / f"{name}_peak_indices.json", peak_rows)
    np.save(out_dir / f"{name}_pred.npy", np.ascontiguousarray(pred.astype(np.float32)))
    return summary, rows, m

def features_batch(X, h):
    u, b, v, g = frontend_features_np(X, h)
    g = np.asarray(g, dtype=np.float64).reshape(-1)
    z = np.stack([v / g[:, None], b / g[:, None]], axis=-1).astype(np.float32)
    return z, v, b, g

def reconstruct_batch(v, r, h):
    return reconstruct_from_detail_np(v + r, h)

def run_int_group(label, bits_w, bits_a, acc_bits, hyp_bits, sd, ranges, X_val, h, batch=8):
    net = IntCNN(bits_w, bits_a, acc_bits, hyp_bits, label)
    net.load_fp32(sd); net.set_ranges(ranges); net.build()
    preds = []
    t0 = time.time()
    for start in range(0, len(X_val), batch):
        xb = X_val[start:start+batch]
        z, v, b, g = features_batch(xb, h)
        if net.first_overflow is not None:
            print("PAUSE overflow", net.first_overflow)
            break
        r_norm = net.forward(z, win_offset=start)
        r = r_norm * g[:, None]
        y = reconstruct_batch(v, r, h)
        preds.append(y.astype(np.float64))
        if (start // batch) % 20 == 0:
            print(f"{label} {start}/{len(X_val)} elapsed={time.time()-t0:.1f}s")
    pred = np.concatenate(preds, axis=0) if preds else np.zeros((0, 3600))
    # save quant params
    params = net.export_params()
    outp = WORK/"models"/label
    outp.mkdir(parents=True, exist_ok=True)
    save_json(outp/"quant_params.json", params)
    for name, wq in net.wq.items():
        np.save(outp/f"wq_{name}.npy", wq.astype(np.int32 if bits_w<=8 else np.int32))
        if name in net.bq:
            np.save(outp/f"bq_{name}.npy", net.bq[name].astype(np.int64))
    save_json(WORK/"results/overflow"/f"{label}_overflow.json", {
        "first_overflow": net.first_overflow,
        "hyp_overflow_count": net.hyp_overflow_count,
        "ov_stats": net.ov_stats,
        "layer_extrema": params["layer_extrema"],
        "sat": net.sat,
        "completed_windows": int(pred.shape[0]),
    })
    return pred, net

def run_w8a8_litert(X_val, h):
    from ai_edge_litert.interpreter import Interpreter
    path = WORK/"models/w8a8/cnn_w8a8.tflite"
    if not path.exists():
        return None, {"status": "incomplete", "reason": "missing tflite"}
    results = {}
    # Probe Interpreter signature for reference / op resolver
    import inspect
    sig = str(inspect.signature(Interpreter.__init__))
    engines = [("AUTO", dict(num_threads=1))]
    # common LiteRT/TFLite reference path: experimental_op_resolver_type or similar
    try:
        from ai_edge_litert.interpreter import OpResolverType
        engines = [
            ("BUILTIN_REF", dict(num_threads=1, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)),
            ("AUTO", dict(num_threads=1, experimental_op_resolver_type=OpResolverType.AUTO)),
        ]
    except Exception:
        engines = [("AUTO", dict(num_threads=1)), ("BUILTIN_REF_FALLBACK_NUM_THREADS1", dict(num_threads=1))]
    for eng_name, kwargs in engines:
        try:
            it = Interpreter(model_path=str(path), **kwargs)
            it.allocate_tensors()
            inn = it.get_input_details()[0]
            out = it.get_output_details()[0]
            preds = []
            codes = []
            for i in range(len(X_val)):
                z, v, b, g = features_batch(X_val[i:i+1], h)
                z_nhwc = z[:, None, :, :].astype(np.float32)  # (1,1,1200,2)
                if inn["dtype"] == np.int8:
                    scale, zp = inn["quantization"]
                    q = np.clip(np.rint(z_nhwc / scale + zp), -128, 127).astype(np.int8)
                    it.set_tensor(inn["index"], q)
                else:
                    it.set_tensor(inn["index"], z_nhwc)
                it.invoke()
                o = it.get_tensor(out["index"])
                codes.append(o.copy())
                if out["dtype"] == np.int8:
                    oscale, ozp = out["quantization"]
                    r_norm = (o.astype(np.float64) - ozp) * oscale
                else:
                    r_norm = o.astype(np.float64)
                r_norm = r_norm.reshape(1, 1200)
                r = r_norm * float(g[0])
                y = reconstruct_batch(v, r, h)
                preds.append(y[0])
            pred = np.stack(preds, axis=0)
            results[eng_name] = {
                "pred": pred,
                "out_code_sha256": sha_arr(np.concatenate([c.reshape(1,-1) for c in codes], axis=0)),
            }
            print(eng_name, "done", pred.shape)
        except Exception as e:
            results[eng_name] = {"error": repr(e)}
    if "BUILTIN_REF" in results and "pred" in results["BUILTIN_REF"]:
        primary = results["BUILTIN_REF"]["pred"]
    elif "AUTO" in results and "pred" in results["AUTO"]:
        primary = results["AUTO"]["pred"]
    else:
        return None, {"status": "incomplete", "results": {k: {kk:vv for kk,vv in d.items() if kk!="pred"} for k,d in results.items()}}
    meta = {k: {kk: vv for kk, vv in d.items() if kk != "pred"} for k, d in results.items()}
    if "BUILTIN_REF" in results and "AUTO" in results and "pred" in results["AUTO"] and "pred" in results["BUILTIN_REF"]:
        d = np.max(np.abs(results["BUILTIN_REF"]["pred"] - results["AUTO"]["pred"]))
        meta["max_abs_diff_REF_vs_AUTO"] = float(d)
        meta["code_sha_equal"] = results["BUILTIN_REF"].get("out_code_sha256") == results["AUTO"].get("out_code_sha256")
    meta["status"] = "ok"
    return primary, meta

def compare_to_fp32(name, pred, fp32_pred, fp32_summary, records, rows_fp32):
    diff = pred.astype(np.float64) - fp32_pred.astype(np.float64)
    rms = float(np.sqrt(np.mean(diff**2)))
    maxabs = float(np.max(np.abs(diff)))
    # per-window ImSNR loss computed outside
    return {"rms_mV": rms, "max_abs_mV": maxabs}

def main():
    for label in ("fp32", "w16a16", "w8a8", "w4a4"):
        (WORK/"waveforms"/label).mkdir(exist_ok=True,parents=True)
    h = load_or_make_fir(WORK/"data/ref/fir_coeffs_fp32.npy")
    wpath = WORK/"weights/deploy_candidate.pt"
    if not wpath.exists():
        wpath = WORK/"weights/seed1_B_best.pt"
    blob = torch.load(wpath, map_location="cpu", weights_only=True)
    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    ranges = json.loads((WORK/"calibration/activation_ranges.json").read_text())
    X_val = np.load(WORK/"data/X_val.npy")
    y_val = np.load(WORK/"data/y_val.npy")
    rnd_val = np.load(WORK/"data/rnd_val.npy")
    records = [row["record"] for row in csv.DictReader((WORK/"data/val_index.csv").open())]
    fp32_pred = np.load(WORK/"results/fp32/fp32_pred.npy")
    fp32_sum = json.loads((WORK/"results/fp32/fp32_summary.json").read_text())

    # W16A16
    print("=== W16A16 ===")
    pred16, net16 = run_int_group("w16a16", 16, 16, 64, 32, sd, ranges, X_val, h, batch=16)
    if pred16.shape[0] == N_VAL:
        np.save(WORK/"waveforms/w16a16/pred.npy", pred16.astype(np.float32))
        s16, _, _ = evaluate_pred("w16a16", y_val, X_val, pred16, records, rnd_val, WORK/"results/w16a16")
    else:
        s16 = {"incomplete": True, "n": int(pred16.shape[0])}
        save_json(WORK/"results/w16a16/w16a16_summary.json", s16)

    # W4A4
    print("=== W4A4 ===")
    pred4, net4 = run_int_group("w4a4", 4, 4, 32, None, sd, ranges, X_val, h, batch=16)
    if pred4.shape[0] == N_VAL:
        np.save(WORK/"waveforms/w4a4/pred.npy", pred4.astype(np.float32))
        s4, _, _ = evaluate_pred("w4a4", y_val, X_val, pred4, records, rnd_val, WORK/"results/w4a4")
    else:
        s4 = {"incomplete": True, "n": int(pred4.shape[0])}
        save_json(WORK/"results/w4a4/w4a4_summary.json", s4)

    # W8A8
    print("=== W8A8 LiteRT ===")
    pred8, meta8 = run_w8a8_litert(X_val, h)
    save_json(WORK/"results/w8a8/litert_meta.json", meta8)
    if pred8 is not None and pred8.shape[0] == N_VAL:
        np.save(WORK/"waveforms/w8a8/pred.npy", pred8.astype(np.float32))
        s8, _, _ = evaluate_pred("w8a8", y_val, X_val, pred8, records, rnd_val, WORK/"results/w8a8",
                                 extra={"litert": meta8})
    else:
        s8 = {"incomplete": True, "meta": meta8}
        save_json(WORK/"results/w8a8/w8a8_summary.json", s8)

    # comparisons vs FP32
    cmp = {"fp32_ImSNR_eq": fp32_sum["mean_ImSNR_record_equal"], "fp32_F1": fp32_sum["F1"]}
    for name, pred, summ in [("w16a16", pred16 if pred16.shape[0]==N_VAL else None, s16),
                             ("w8a8", pred8, s8),
                             ("w4a4", pred4 if pred4.shape[0]==N_VAL else None, s4)]:
        if pred is None or summ.get("incomplete"):
            cmp[name] = {"status": "incomplete"}
            continue
        d = compare_to_fp32(name, pred, fp32_pred, fp32_sum, records, None)
        imsnr_loss = fp32_sum["mean_ImSNR_record_equal"] - summ["mean_ImSNR_record_equal"]
        # per-record equal-weight loss
        per_rec_loss = {rid: fp32_sum["per_record_ImSNR"][rid] - summ["per_record_ImSNR"][rid] for rid in DEV_RECORDS}
        eq_loss = float(np.mean(list(per_rec_loss.values())))
        f1_delta = summ["F1"] - fp32_sum["F1"]
        # negative gain window changes
        fp32_rows = list(csv.DictReader((WORK/"results/fp32/fp32_per_window.csv").open()))
        q_rows = list(csv.DictReader((WORK/f"results/{name}/{name}_per_window.csv").open()))
        fp32_neg = {int(r["val_index"]) for r in fp32_rows if float(r["ImSNR"]) < 0}
        q_neg = {int(r["val_index"]) for r in q_rows if float(r["ImSNR"]) < 0}
        cmp[name] = {
            **d,
            "ImSNR_eq": summ["mean_ImSNR_record_equal"],
            "ImSNR_loss_eq": eq_loss,
            "ImSNR_loss_window_mean_diff": imsnr_loss,
            "per_record_ImSNR_loss": per_rec_loss,
            "F1": summ["F1"], "F1_delta": f1_delta,
            "TP": summ["TP"], "FP": summ["FP"], "FN": summ["FN"],
            "beat_agree": summ["equal_count"],
            "neg_gain": summ["neg_ImSNR_windows"],
            "neg_new": sorted(q_neg - fp32_neg),
            "neg_gone": sorted(fp32_neg - q_neg),
            "INT8_target_ok": (eq_loss <= INT8_IMSNR_LOSS_TARGET) if name=="w8a8" else None,
        }
    save_json(WORK/"results/compare/vs_fp32.json", cmp)
    print(json.dumps(cmp, indent=2))

if __name__ == "__main__":
    main()
