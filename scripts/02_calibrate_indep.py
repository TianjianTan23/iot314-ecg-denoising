# -*- coding: utf-8 -*-
"""Independent calibration on 320 cal_idx windows (noisy input + lambda only)."""
from __future__ import annotations
import sys, csv, json, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import torch

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "source"))
from common import N_CAL, EXPECTED_CAL_IDX, sha_arr, sha_file, save_json
from frontend import load_or_make_fir, frontend_features_np
from fp32_collector import CollectingUNet
from quant_utils import state_digest_from_sd, noise_bin_lambda

def index_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    X_cal = np.load(WORK/"data/X_cal.npy")
    rnd_cal = np.load(WORK/"data/rnd_cal.npy")
    cal_idx = np.load(WORK/"data/cal_idx_old_fit.npy")
    cal_rows = list(csv.DictReader((WORK/"data/cal_index.csv").open()))
    assert len(X_cal) == N_CAL == len(rnd_cal) == len(cal_idx) == len(cal_rows)
    assert index_hash(cal_idx) == EXPECTED_CAL_IDX

    h = load_or_make_fir(WORK/"data/ref/fir_coeffs_fp32.npy")

    sel = json.loads((WORK/"results/selection/family_selection.json").read_text())
    fam = sel["selected_family"]
    wpath = WORK/"weights"/f"seed1_{fam}_best.pt"
    blob = torch.load(wpath, map_location="cpu", weights_only=True)
    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    net = CollectingUNet().to(device)
    net.load_state_dict(sd, strict=True)
    net.eval()
    digest = state_digest_from_sd(net.state_dict())

    selected = []
    ranges = {}
    zs = []
    counts = {}
    with torch.no_grad():
        for order in range(N_CAL):
            row = cal_rows[order]
            x = X_cal[order]
            lam = float(rnd_cal[order])
            bname = noise_bin_lambda(lam)
            counts[bname] = counts.get(bname, 0) + 1
            u, b, v, g = frontend_features_np(x[None, :], h)
            g = float(np.asarray(g).reshape(-1)[0])
            z = np.stack([v[0]/g, b[0]/g], axis=-1).astype(np.float32)
            assert z.shape == (1200, 2)
            zs.append(z)
            selected.append({
                "calib_order": order,
                "bin": bname,
                "old_fit_index": int(cal_idx[order]),
                "record": row["record"],
                "local_idx": int(row["local_idx"]),
                "lead": int(row["lead"]),
                "lambda": lam,
                "input_sha256": sha_arr(x.astype(np.float32)),
                "z_sha256": sha_arr(z),
                "g": g,
            })
            zt = torch.from_numpy(z[None, ...]).to(device)
            net.collect = True
            net.acts = {}
            _ = net(zt)
            for name, t in net.acts.items():
                a = t.detach().cpu().numpy().astype(np.float64)
                mn = float(a.min()); mx = float(a.max())
                if name not in ranges:
                    ranges[name] = {"min": mn, "max": mx}
                else:
                    ranges[name]["min"] = min(ranges[name]["min"], mn)
                    ranges[name]["max"] = max(ranges[name]["max"], mx)
            net.collect = False

    assert len(selected) == N_CAL
    Z = np.stack(zs, axis=0).astype(np.float32)
    assert Z.shape == (320, 1200, 2)

    calib_dir = WORK/"calibration"
    calib_dir.mkdir(exist_ok=True)
    with (calib_dir/"calib_index.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0].keys()))
        w.writeheader(); w.writerows(selected)
    np.save(calib_dir/"calib_z.npy", np.ascontiguousarray(Z))
    save_json(calib_dir/"activation_ranges.json", ranges)
    np.save(calib_dir/"calib_old_fit_indices.npy", np.asarray(cal_idx, dtype=np.int64))

    payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "n": N_CAL,
        "counts": counts,
        "cal_idx_sha256": EXPECTED_CAL_IDX,
        "weight_path": str(wpath.relative_to(WORK)),
        "selected_family": fam,
        "weight_state_digest": digest,
        "device": str(device),
        "ranges": ranges,
        "calib_index_sha256": sha_file(calib_dir/"calib_index.csv"),
        "calib_z_sha256": sha_arr(Z),
        "calib_z_shape": list(Z.shape),
        "note": "independent 320-window calibration; noisy input + lambda only; no clean target; no val/test",
    }
    save_json(calib_dir/"calibration_lock.json", payload)
    save_json(calib_dir/"calibration_lock.sha256.json", {
        "sha256": sha_file(calib_dir/"calibration_lock.json"),
        "calib_index_sha256": payload["calib_index_sha256"],
        "calib_z_sha256": payload["calib_z_sha256"],
    })
    print(json.dumps({
        "n": N_CAL, "counts": counts, "z_shape": list(Z.shape),
        "family": fam, "digest": digest[:16],
        "input_min": ranges.get("input",{}).get("min"),
        "input_max": ranges.get("input",{}).get("max"),
    }, indent=2))

if __name__ == "__main__":
    main()
