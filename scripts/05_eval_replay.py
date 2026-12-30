# -*- coding: utf-8 -*-
"""Replay best weights on validation; full metrics + empty-peak stats; independent recalc."""
from __future__ import annotations
import sys, csv, json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from common import DEV_RECORDS, N_VAL, METRIC_BATCH, save_json, sha_arr
from frontend import load_or_make_fir
from model import LightUNet, count_params
from pipeline import DenoisePipeline
from metrics import (
    author_metrics_batched, detect_peaks, match_peaks, classify_peak_window,
    noise_bin_lambda, fft_band_residuals,
)

def state_digest(model):
    import hashlib
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())
    return h.hexdigest()

def evaluate_pred(name, clean, noisy, pred, records, lambdas, out_dir: Path, extra=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    m = author_metrics_batched(clean, noisy, pred, METRIC_BATCH)
    rows = []
    tp=fp=fn=0
    both_empty=ref_empty=out_empty=both_peaks=anomaly=0
    equal_count=0
    equal_excl_both_empty=0
    denom_excl=0
    abs_err_sum=0
    match_count=0
    peak_rows = []
    for i in range(len(clean)):
        pr, sr, mr = detect_peaks(clean[i])
        po, so, mo = detect_peaks(pred[i])
        cls = classify_peak_window(len(pr), len(po), sr, so)
        if cls == "anomaly":
            anomaly += 1
            tpi=fpi=fni=0; abss=0; mc=0
        else:
            if cls == "both_empty": both_empty += 1
            elif cls == "ref_empty_only": ref_empty += 1
            elif cls == "out_empty_only": out_empty += 1
            else: both_peaks += 1
            tpi, fpi, fni, abss, mc = match_peaks(pr, po)
            tp += tpi; fp += fpi; fn += fni
            abs_err_sum += abss; match_count += mc
            if len(pr) == len(po): equal_count += 1
            if not (len(pr) == 0 and len(po) == 0):
                denom_excl += 1
                if len(pr) == len(po): equal_excl_both_empty += 1
        # consistency checks
        if cls != "anomaly":
            assert tpi + fni == len(pr)
            assert tpi + fpi == len(po)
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
        peak_rows.append({
            "val_index": i, "ref_peaks": pr.tolist(), "out_peaks": po.tolist(), "class": cls,
        })
    rec_im = {}
    for rid in DEV_RECORDS:
        idx = [i for i,r in enumerate(records) if r == rid]
        rec_im[rid] = float(np.mean(m["ImSNR"][idx]))
    mean_imsnr_eq = float(np.mean(list(rec_im.values())))
    f1 = (2*tp/(2*tp+fp+fn)) if (2*tp+fp+fn)>0 else float("nan")
    mae_samples = (abs_err_sum / match_count) if match_count>0 else float("nan")
    mae_ms = mae_samples / 360.0 * 1000.0 if match_count>0 else float("nan")
    # empty-peak concentration by record
    empty_by_rec = {}
    for rid in DEV_RECORDS:
        sub = [row for row in rows if row["record"]==rid]
        empty_by_rec[rid] = {
            "both_empty": sum(1 for r in sub if r["class"]=="both_empty"),
            "ref_empty_only": sum(1 for r in sub if r["class"]=="ref_empty_only"),
            "out_empty_only": sum(1 for r in sub if r["class"]=="out_empty_only"),
            "anomaly": sum(1 for r in sub if r["class"]=="anomaly"),
            "n": len(sub),
        }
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
        "empty_by_record": empty_by_rec,
        "fft_bands": fft_band_residuals(clean.astype(np.float64), noisy.astype(np.float64), pred.astype(np.float64)),
    }
    if extra:
        summary.update(extra)
    assert summary["valid_class_sum"] == N_VAL
    with (out_dir / f"{name}_per_window.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    # per-record CSV
    with (out_dir / f"{name}_per_record.csv").open("w", newline="") as f:
        fields = ["record","n","ImSNR_mean","SSD_mean","MAD_mean","PRD_mean","CosSim_mean","TP","FP","FN","both_empty","anomaly"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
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
                "both_empty": sum(1 for r in sub if r["class"]=="both_empty"),
                "anomaly": sum(1 for r in sub if r["class"]=="anomaly"),
            })
    save_json(out_dir / f"{name}_summary.json", summary)
    save_json(out_dir / f"{name}_peak_indices.json", peak_rows)
    np.save(out_dir / f"{name}_pred.npy", np.ascontiguousarray(pred.astype(np.float32)))
    return summary, rows, m

def replay_best(root: Path, family: str, seed: int):
    root = Path(root)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train_dir = root / "results" / "train" / f"seed{seed}_{family}"
    out_dir = root / "results" / "eval" / f"seed{seed}_{family}"
    meta = json.loads((train_dir / "train_meta.json").read_text())
    sd = torch.load(train_dir / "best.pt", map_location="cpu")
    if isinstance(sd, dict) and "model" in sd:
        score_saved = sd.get("score"); epoch_saved = sd.get("epoch")
        sd = sd["model"]
    else:
        score_saved = meta["best_score"]; epoch_saved = meta["best_epoch"]

    X_val = np.load(root / "data/X_val.npy")
    y_val = np.load(root / "data/y_val.npy")
    rnd_val = np.load(root / "data/rnd_val.npy")
    records = [row["record"] for row in csv.DictReader((root/"data/val_index.csv").open())]
    h = load_or_make_fir(root / "data/ref/fir_coeffs_fp32.npy")
    pipe = DenoisePipeline(torch.from_numpy(h)).to(device)
    pipe.cnn.load_state_dict(sd)
    pipe.eval()
    assert count_params(pipe.cnn) == 25133
    digest = state_digest(pipe.cnn)

    preds = []
    with torch.no_grad():
        for start in range(0, len(X_val), 64):
            xb = torch.from_numpy(X_val[start:start+64]).to(device)
            yb, *_ = pipe(xb)
            preds.append(yb.cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    # also compare to training-time saved pred if present
    diff_max = None
    saved_pred_path = train_dir / "best_pred_val.npy"
    if saved_pred_path.exists():
        sp = np.load(saved_pred_path)
        diff_max = float(np.max(np.abs(sp.astype(np.float64) - pred.astype(np.float64))))

    summary, rows, m = evaluate_pred(
        f"seed{seed}_{family}", y_val, X_val, pred, records, rnd_val, out_dir,
        extra={
            "best_epoch": epoch_saved,
            "train_best_score": score_saved,
            "replay_ImSNR_record_equal": None,  # filled below
            "weight_sha256": digest,
            "max_abs_diff_vs_train_pred": diff_max,
        },
    )
    summary["replay_ImSNR_record_equal"] = summary["mean_ImSNR_record_equal"]
    summary["score_diff_vs_train"] = float(summary["mean_ImSNR_record_equal"] - float(score_saved))
    save_json(out_dir / f"seed{seed}_{family}_summary.json", summary)
    # waveforms for independent recalc
    wf = root / "waveforms" / f"seed{seed}_{family}"
    wf.mkdir(parents=True, exist_ok=True)
    np.save(wf / "pred.npy", np.ascontiguousarray(pred.astype(np.float32)))
    # do not copy clean/noisy test; val only — already in data/
    print(json.dumps({
        "family": family, "seed": seed,
        "ImSNR_eq": summary["mean_ImSNR_record_equal"],
        "F1": summary["F1"],
        "score_diff": summary["score_diff_vs_train"],
        "diff_pred": diff_max,
        "anomaly": summary["anomaly"],
        "both_empty": summary["both_empty"],
    }, indent=2))
    return summary

if __name__ == "__main__":
    replay_best(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
