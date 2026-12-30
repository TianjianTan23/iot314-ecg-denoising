# -*- coding: utf-8 -*-
"""Paired bootstrap over 14 records + RQ decision table."""
from __future__ import annotations
import json, sys, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "source"))
from step5_paths import (
    BOOTSTRAP_N, BOOTSTRAP_SEED, PARAM_LIGHT, PARAM_TFCDIFF, N_RECORDS, WINDOWS_PER_RECORD,
)
from common import sha_arr, save_json


METHODS = ["Raw", "Butterworth", "Wiener", "Multirate_r0", "TFCDiff-1", "B_FP32", "B_W8A8"]
TRAD = ["Butterworth", "Wiener", "Multirate_r0"]


def load_rows(name):
    path = WORK / "results" / name / f"{name}_per_window.csv"
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        r["test_index"] = int(r["test_index"])
        r["ImSNR"] = float(r["ImSNR"])
        r["TP"] = int(r["TP"]); r["FP"] = int(r["FP"]); r["FN"] = int(r["FN"])
        r["n_ref"] = int(r["n_ref"]); r["n_out"] = int(r["n_out"])
        r["matched_abs_sum"] = int(r["matched_abs_sum"])
        r["lambda"] = float(r["lambda"])
    return rows


def record_order(rows):
    # preserve first-seen record order
    seen = []
    for r in rows:
        if r["record"] not in seen:
            seen.append(r["record"])
    return seen


def group_by_record(rows, records):
    g = {rid: [] for rid in records}
    for r in rows:
        g[r["record"]].append(r)
    for rid in records:
        assert len(g[rid]) == WINDOWS_PER_RECORD
    return g


def f1_from_counts(tp, fp, fn):
    den = 2 * tp + fp + fn
    return (2 * tp / den) if den > 0 else float("nan")


def stats_for_selection(groups, records_sel):
    """Record-equal ImSNR, pooled F1, beat agreement, MAE over selected record list (with replacement)."""
    ims = []
    tp = fp = fn = 0
    equal = 0
    total_w = 0
    abs_sum = 0
    match_count = 0
    for rid in records_sel:
        rows = groups[rid]
        ims.append(float(np.mean([r["ImSNR"] for r in rows])))
        for r in rows:
            tp += r["TP"]; fp += r["FP"]; fn += r["FN"]
            if r["n_ref"] == r["n_out"]:
                equal += 1
            total_w += 1
            abs_sum += r["matched_abs_sum"]
            # matched count approximated as TP
            match_count += r["TP"]
    mae = ((abs_sum / match_count) / 360.0 * 1000.0) if match_count > 0 else float("nan")
    return {
        "imsnr_eq": float(np.mean(ims)),
        "F1": f1_from_counts(tp, fp, fn),
        "beat_agree": equal / total_w,
        "MAE_ms": mae,
        "TP": tp, "FP": fp, "FN": fn,
    }


def percentile_ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, dtype=np.float64)
    return float(np.percentile(x, lo, method="linear")), float(np.percentile(x, hi, method="linear"))


def main():
    for directory in ("bootstrap","report"):
        (WORK/directory).mkdir(exist_ok=True)
    summaries = json.loads((WORK / "results/all_method_summaries.json").read_text())
    rows = {m: load_rows(m) for m in METHODS}
    records = record_order(rows["Raw"])
    assert len(records) == N_RECORDS
    groups = {m: group_by_record(rows[m], records) for m in METHODS}

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    mat = rng.integers(0, N_RECORDS, size=(BOOTSTRAP_N, N_RECORDS), endpoint=False)
    np.save(WORK / "bootstrap/record_index_matrix.npy", mat.astype(np.int64))
    mat_sha = sha_arr(np.ascontiguousarray(mat.astype(np.int64)))
    save_json(WORK / "bootstrap/matrix_meta.json", {
        "shape": list(mat.shape),
        "seed": BOOTSTRAP_SEED,
        "sha256": mat_sha,
        "records": records,
    })

    # Point estimates
    point = {m: {
        "imsnr_window": summaries[m]["mean_ImSNR_window"],
        "imsnr_eq": summaries[m]["mean_ImSNR_record_equal"],
        "F1": summaries[m]["F1"],
        "beat_agree": summaries[m]["equal_count_frac"],
        "MAE_ms": summaries[m]["peak_MAE_ms"],
    } for m in METHODS}

    trad_point = {m: point[m]["imsnr_eq"] for m in TRAD}
    best_trad_name = max(trad_point, key=trad_point.get)
    best_trad_val = trad_point[best_trad_name]

    param_red = 1.0 - PARAM_LIGHT / PARAM_TFCDIFF
    d_imsnr_tf = point["B_W8A8"]["imsnr_window"] - point["TFCDiff-1"]["imsnr_window"]
    d_imsnr_tf_eq = point["B_W8A8"]["imsnr_eq"] - point["TFCDiff-1"]["imsnr_eq"]
    d_imsnr_trad = point["B_W8A8"]["imsnr_window"] - max(point[m]["imsnr_window"] for m in TRAD)
    d_imsnr_trad_each = {m: point["B_W8A8"]["imsnr_window"] - point[m]["imsnr_window"] for m in TRAD}
    d_f1_pp = 100.0 * (point["B_W8A8"]["F1"] - point["TFCDiff-1"]["F1"])
    d_quant = point["B_W8A8"]["imsnr_window"] - point["B_FP32"]["imsnr_window"]
    d_quant_eq = point["B_W8A8"]["imsnr_eq"] - point["B_FP32"]["imsnr_eq"]

    # Bootstrap distributions for key deltas (record-equal ImSNR and F1)
    boot = {
        "int8_minus_tfcdiff_imsnr_eq": [],
        "int8_minus_besttrad_imsnr_eq": [],
        "int8_minus_tfcdiff_F1_pp": [],
        "int8_minus_fp32_imsnr_eq": [],
        "best_trad_name": [],
        "fp32_minus_tfcdiff_imsnr_eq": [],
        "fp32_minus_besttrad_imsnr_eq": [],
    }
    for b in range(BOOTSTRAP_N):
        sel = [records[i] for i in mat[b]]
        st = {m: stats_for_selection(groups[m], sel) for m in METHODS}
        # best traditional re-chosen inside resample by mean of three? instruction:
        # "最佳传统方法在每次重采样内重新取三法均值最大者"
        # mean of the three = the one with largest mean ImSNR among the three
        bt_name = max(TRAD, key=lambda m: st[m]["imsnr_eq"])
        boot["best_trad_name"].append(bt_name)
        boot["int8_minus_tfcdiff_imsnr_eq"].append(st["B_W8A8"]["imsnr_eq"] - st["TFCDiff-1"]["imsnr_eq"])
        boot["int8_minus_besttrad_imsnr_eq"].append(st["B_W8A8"]["imsnr_eq"] - st[bt_name]["imsnr_eq"])
        boot["int8_minus_tfcdiff_F1_pp"].append(100.0 * (st["B_W8A8"]["F1"] - st["TFCDiff-1"]["F1"]))
        boot["int8_minus_fp32_imsnr_eq"].append(st["B_W8A8"]["imsnr_eq"] - st["B_FP32"]["imsnr_eq"])
        boot["fp32_minus_tfcdiff_imsnr_eq"].append(st["B_FP32"]["imsnr_eq"] - st["TFCDiff-1"]["imsnr_eq"])
        boot["fp32_minus_besttrad_imsnr_eq"].append(st["B_FP32"]["imsnr_eq"] - st[bt_name]["imsnr_eq"])
        if (b + 1) % 2000 == 0:
            print(f"bootstrap {b+1}/{BOOTSTRAP_N}", flush=True)

    cis = {}
    for k, v in boot.items():
        if k == "best_trad_name":
            # frequency
            from collections import Counter
            cis[k] = dict(Counter(v))
            continue
        lo, hi = percentile_ci(v)
        cis[k] = {"mean": float(np.mean(v)), "p2.5": lo, "p97.5": hi}

    # per-record differences INT8 - TFCDiff / traditional / FP32
    per_rec = []
    for rid in records:
        row = {"record": rid}
        for m in METHODS:
            row[f"ImSNR_{m}"] = float(np.mean([r["ImSNR"] for r in groups[m][rid]]))
        row["INT8_minus_TFCDiff"] = row["ImSNR_B_W8A8"] - row["ImSNR_TFCDiff-1"]
        row["INT8_minus_Butterworth"] = row["ImSNR_B_W8A8"] - row["ImSNR_Butterworth"]
        row["INT8_minus_Wiener"] = row["ImSNR_B_W8A8"] - row["ImSNR_Wiener"]
        row["INT8_minus_Multirate_r0"] = row["ImSNR_B_W8A8"] - row["ImSNR_Multirate_r0"]
        row["INT8_minus_FP32"] = row["ImSNR_B_W8A8"] - row["ImSNR_B_FP32"]
        row["INT8_minus_bestTrad_point"] = row["ImSNR_B_W8A8"] - max(row[f"ImSNR_{m}"] for m in TRAD)
        per_rec.append(row)
    n_improved_vs_tf = sum(1 for r in per_rec if r["INT8_minus_TFCDiff"] > 0)
    n_improved_vs_trad = sum(1 for r in per_rec if r["INT8_minus_bestTrad_point"] > 0)

    # leave-one-out means of INT8-TFCDiff window/eq
    loo = []
    for leave in records:
        keep = [r for r in records if r != leave]
        d = float(np.mean([
            float(np.mean([x["ImSNR"] for x in groups["B_W8A8"][rid]])) -
            float(np.mean([x["ImSNR"] for x in groups["TFCDiff-1"][rid]]))
            for rid in keep
        ]))
        loo.append({"left_out": leave, "INT8_minus_TFCDiff_eq": d})
    loo_range = [min(x["INT8_minus_TFCDiff_eq"] for x in loo), max(x["INT8_minus_TFCDiff_eq"] for x in loo)]

    # RQ decisions — primary ImSNR comparisons use window means as author table; also report eq
    decisions = []
    def add(name, point_val, threshold, op, ci=None, notes=""):
        if op == ">=":
            point_ok = point_val >= threshold
            ci_ok = (ci["p2.5"] >= threshold) if ci else None
        elif op == ">":
            point_ok = point_val > threshold
            ci_ok = (ci["p2.5"] > threshold) if ci else None
        else:
            raise ValueError(op)
        decisions.append({
            "criterion": name,
            "point": point_val,
            "threshold": threshold,
            "op": op,
            "point_pass": bool(point_ok),
            "ci": ci,
            "ci_lower_supports": ci_ok,
            "notes": notes,
        })

    add("param_reduction", param_red, 0.99, ">=", notes="1-25133/4115009; no bootstrap")
    add("imsnr_vs_tfcdiff_window", d_imsnr_tf, -1.0, ">=",
        notes="point uses window mean; bootstrap CI uses record-equal")
    add("imsnr_vs_tfcdiff_record_eq", d_imsnr_tf_eq, -1.0, ">=", ci=cis["int8_minus_tfcdiff_imsnr_eq"])
    add("imsnr_vs_best_traditional_window", d_imsnr_trad, 0.0, ">",
        notes=f"best_trad_point={best_trad_name}; each={d_imsnr_trad_each}")
    add("imsnr_vs_best_traditional_record_eq", point["B_W8A8"]["imsnr_eq"] - best_trad_val, 0.0, ">",
        ci=cis["int8_minus_besttrad_imsnr_eq"], notes=f"point best={best_trad_name}")
    add("beat_f1_pp", d_f1_pp, -1.0, ">=", ci=cis["int8_minus_tfcdiff_F1_pp"])
    add("quant_imsnr_window", d_quant, -0.25, ">=", notes="INT8-FP32 window mean")
    add("quant_imsnr_record_eq", d_quant_eq, -0.25, ">=", ci=cis["int8_minus_fp32_imsnr_eq"])
    fp32_deltas = {
        "FP32_minus_TFCDiff_window": point["B_FP32"]["imsnr_window"] - point["TFCDiff-1"]["imsnr_window"],
        "FP32_minus_TFCDiff_eq": point["B_FP32"]["imsnr_eq"] - point["TFCDiff-1"]["imsnr_eq"],
        "FP32_minus_bestTrad_window": point["B_FP32"]["imsnr_window"] - max(point[m]["imsnr_window"] for m in TRAD),
        "FP32_minus_each_trad_window": {m: point["B_FP32"]["imsnr_window"] - point[m]["imsnr_window"] for m in TRAD},
        "FP32_minus_INT8_window": point["B_FP32"]["imsnr_window"] - point["B_W8A8"]["imsnr_window"],
        "bootstrap_fp32_minus_tfcdiff_eq": cis["fp32_minus_tfcdiff_imsnr_eq"],
        "bootstrap_fp32_minus_besttrad_eq": cis["fp32_minus_besttrad_imsnr_eq"],
    }

    out = {
        "point": point,
        "param_reduction": param_red,
        "best_traditional_point": {"name": best_trad_name, "imsnr_eq": best_trad_val,
                                   "imsnr_window": point[best_trad_name]["imsnr_window"]},
        "deltas": {
            "INT8_minus_TFCDiff_window": d_imsnr_tf,
            "INT8_minus_TFCDiff_eq": d_imsnr_tf_eq,
            "INT8_minus_bestTrad_window": d_imsnr_trad,
            "INT8_minus_each_trad_window": d_imsnr_trad_each,
            "F1_pp_INT8_minus_TFCDiff": d_f1_pp,
            "INT8_minus_FP32_window": d_quant,
            "INT8_minus_FP32_eq": d_quant_eq,
        },
        "bootstrap_cis": cis,
        "per_record": per_rec,
        "n_improved_vs_tfcdiff": n_improved_vs_tf,
        "n_improved_vs_best_trad": n_improved_vs_trad,
        "leave_one_out": loo,
        "leave_one_out_range": loo_range,
        "fp32_deltas": fp32_deltas,
        "decisions": decisions,
        "caveats": [
            "14-record paired resampling; TFCDiff-1 is a fixed single generation",
            "Intervals are marginal per metric, not a joint guarantee",
            "Overlapping windows are not independent subjects",

        ],
    }
    save_json(WORK / "bootstrap/rq_decision.json", out)
    save_json(WORK / "results/rq_decision.json", out)

    # Figure: paired interval bars with thresholds
    fig, ax = plt.subplots(figsize=(9, 5))
    items = [
        ("INT8−TFCDiff ImSNR (eq)", cis["int8_minus_tfcdiff_imsnr_eq"], -1.0, d_imsnr_tf_eq),
        ("INT8−bestTrad ImSNR (eq)", cis["int8_minus_besttrad_imsnr_eq"], 0.0, point["B_W8A8"]["imsnr_eq"] - best_trad_val),
        ("INT8−TFCDiff F1 (pp)", cis["int8_minus_tfcdiff_F1_pp"], -1.0, d_f1_pp),
        ("INT8−FP32 ImSNR (eq)", cis["int8_minus_fp32_imsnr_eq"], -0.25, d_quant_eq),
    ]
    y = np.arange(len(items))
    for i, (label, ci, thr, pt) in enumerate(items):
        ax.errorbar(pt, i, xerr=[[pt - ci["p2.5"]], [ci["p97.5"] - pt]], fmt="o", color="C0", capsize=4)
        ax.axvline(thr, color="C3", ls="--", lw=1)
        ax.text(0.01, i + 0.25, f"thr={thr}", transform=ax.get_yaxis_transform(), fontsize=8, color="C3")
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items])
    ax.set_xlabel("Paired difference (record-equal / F1 pp)")
    ax.set_title("B34 host5012 paired bootstrap 95% intervals (seed=20261227, B=10000)")
    ax.axvline(0, color="k", lw=0.8)
    fig.tight_layout()
    fig.savefig(WORK / "report/paired_intervals.png", dpi=160)
    fig.savefig(WORK / "bootstrap/paired_intervals.png", dpi=160)


if __name__ == "__main__":
    main()
