# -*- coding: utf-8 -*-
"""Shared constants and hashing for CW2 TFCDiff lightweight Step 2-3."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

SAMPLES = 3600
DS_LEN = 1200
FIR_TAPS = 85
MEAN_WIN = 121
EPS_G = 1.0e-3
RHO_EPS = 1.0e-8
RHO_DELTA = 1.0e-4
TOL_PEAK = 18
DCT_KEEP = 1000
EXPECTED_PARAMS = 25133
EXPECTED_MAC = 5140800
WINDOWS_PER_RECORD = 358
N_TRAIN_POOL = 32578
N_FIT = 25418
N_CAL = 320
N_CAL_POOL = 3580
N_TRAIN_RECORDS = 71
N_CAL_RECORDS = 10
CAL_SEED_RECORDS = 3142026
CAL_SEED_WINDOWS = 3142027
N_VAL = 3580
BATCH = 64
UPDATES_PER_EPOCH = 398
TAIL_BATCH = 10
EPOCHS = 40
LR0 = 1e-3
LR1 = 1e-5
METRIC_BATCH = 50
METRIC_TAIL = 30

EXPECTED_X = "f2161dee79f6f43802dc9910a36baf438cfd4644ce5215a1f3e3bb13f0e77eec"
EXPECTED_Y = "750f5a48288995a17dd208061d749df86c7eba6eaa6801a7abf70311239650ed"
EXPECTED_FIT = "4004c5cbf985063f51a2e896e213a4c6faf9cf365884afba6c36b54d3d07624e"
EXPECTED_FIR = "5e84d4470b5b1e661f6d9d06ac126dd4f422b5130753d13a2197ab89ba7a9e3a"

DEV_RECORDS = [
    "sel100", "sel306", "sel840", "sel16786", "sel14157",
    "sel52", "sel33", "sele0112", "sele0405", "sele0509",
]

def sha_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# Independent calibration (this experiment)
CALIB_PER_BIN = 80  # 320/4; structural check only — actual selection via cal_idx
BINS = [("[0.2,0.6)", 0.2, 0.6), ("[0.6,1.0)", 0.6, 1.0), ("[1.0,1.5)", 1.0, 1.5), ("[1.5,2.0]", 1.5, 2.0000001)]
EXPECTED_TRAIN_IDX = "272a090736c8cc1153534a2edeffedce8ad283c1d3a713723c55ef02dca94443"
EXPECTED_CAL_IDX = "090ab7f33fd0fe6c3c577d98b3807af25eb6c0a2ba8b5d267fe0b0d109355a30"

# Filled after family selection / deploy freeze; placeholder until then
WEIGHT_STATE_DIGEST = '02e3b6b0d592fe9c3520d6385cbd30b20433a99aa1086bdeb0a9530b796ba7e6'

INT8_IMSNR_LOSS_TARGET = 0.25
