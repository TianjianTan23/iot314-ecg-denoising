# -*- coding: utf-8 -*-
"""Family selection across three seeds; write selection report."""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from common import save_json, DEV_RECORDS

def load(p):
    return json.loads(Path(p).read_text())

def main(root: Path):
    root = Path(root)
    seeds = [1,2,3]
    fam_scores = {"A": [], "B": []}
    fam_f1 = {"A": [], "B": []}
    details = {}
    for seed in seeds:
        for fam in ("A", "B"):
            s = load(root/f"results/eval/seed{seed}_{fam}/seed{seed}_{fam}_summary.json")
            fam_scores[fam].append(s["mean_ImSNR_record_equal"])
            fam_f1[fam].append(s["F1"])
            details[f"seed{seed}_{fam}"] = {
                "ImSNR_eq": s["mean_ImSNR_record_equal"],
                "F1": s["F1"],
                "best_epoch": s.get("best_epoch"),
                "per_record_ImSNR": s["per_record_ImSNR"],
                "both_empty": s["both_empty"],
                "anomaly": s["anomaly"],
                "weight_sha256": s.get("weight_sha256"),
            }
    mean_A = float(np.mean(fam_scores["A"]))
    mean_B = float(np.mean(fam_scores["B"]))
    mean_f1_A = float(np.mean(fam_f1["A"]))
    mean_f1_B = float(np.mean(fam_f1["B"]))
    f1_drop_pp = (mean_f1_A - mean_f1_B) * 100.0  # percentage points if F1 in 0..1
    # F1 is fraction; 1 percentage point = 0.01
    exclude_B = (mean_f1_A - mean_f1_B) > 0.01
    select_B = (mean_B > mean_A) and (not exclude_B) and ((mean_f1_A - mean_f1_B) <= 0.01)
    selected = "B" if select_B else "A"
    deploy = details["seed1_" + selected]
    # baselines best
    base = load(root/"results/baselines/all_baselines_summary.json")
    base_best_name = max(base.keys(), key=lambda k: base[k]["mean_ImSNR_record_equal"])
    base_best = base[base_best_name]["mean_ImSNR_record_equal"]
    mr0 = base["Multirate_r0"]["mean_ImSNR_record_equal"]

    # B-A per seed / per person
    ba = {}
    for seed in seeds:
        ba[f"seed{seed}"] = {
            "ImSNR_B_minus_A": details[f"seed{seed}_B"]["ImSNR_eq"] - details[f"seed{seed}_A"]["ImSNR_eq"],
            "F1_B_minus_A": details[f"seed{seed}_B"]["F1"] - details[f"seed{seed}_A"]["F1"],
            "per_record_B_minus_A": {
                rid: details[f"seed{seed}_B"]["per_record_ImSNR"][rid] - details[f"seed{seed}_A"]["per_record_ImSNR"][rid]
                for rid in DEV_RECORDS
            },
        }
    result = {
        "mean_ImSNR_A": mean_A,
        "mean_ImSNR_B": mean_B,
        "mean_F1_A": mean_f1_A,
        "mean_F1_B": mean_f1_B,
        "F1_drop_B_vs_A": mean_f1_A - mean_f1_B,
        "F1_drop_percentage_points": (mean_f1_A - mean_f1_B) * 100.0,
        "exclude_B_due_to_F1": exclude_B,
        "select_B_rule": select_B,
        "selected_family": selected,
        "deploy_candidate": "seed1_" + selected,
        "deploy_ImSNR": deploy["ImSNR_eq"],
        "deploy_weight_sha256": deploy["weight_sha256"],
        "vs_best_traditional": deploy["ImSNR_eq"] - base_best,
        "vs_multirate_r0": deploy["ImSNR_eq"] - mr0,
        "best_traditional": base_best_name,
        "best_traditional_ImSNR": base_best,
        "B_minus_A": ba,
        "details": details,
        "rule": "B only if mean ImSNR strictly higher than A AND mean F1 drop <= 1 percentage point; else A. Unrounded.",
    }
    save_json(root/"results/selection/family_selection.json", result)
    print(json.dumps({k: result[k] for k in result if k not in ("details","B_minus_A")}, indent=2))
    return result

if __name__ == "__main__":
    main(Path(sys.argv[1]))
