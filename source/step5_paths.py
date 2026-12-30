# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
EXPECTED = {
    "tflite_file": "60ce6c6c5c816c99355a651e8776f16fa803ac5ab442ed848d6116168b7ce601",
    "deploy_tflite_file": "72c716ad5996474b16d567f12c7401a4da889aa1c84e33bbe0ab941c402b44ef",
    "pt_file": "0ddf4af87d67c2c4fc10e55912888bbb9abc833e098f9e841bdbba74fcaf547e",
    "fp32_tensor_digest": "02e3b6b0d592fe9c3520d6385cbd30b20433a99aa1086bdeb0a9530b796ba7e6",
    "fir_arr": "5e84d4470b5b1e661f6d9d06ac126dd4f422b5130753d13a2197ab89ba7a9e3a",
    "X_fit": "6694ea9ee372de2c2b0e6853bc74d19aa5a191c2a807e6c2ddca2628834903ff",
    "y_fit": "1772aba7272edd8db045b2aca20940b38acf028f083efb07e29fab626b4a110e",
    "train_idx": "272a090736c8cc1153534a2edeffedce8ad283c1d3a713723c55ef02dca94443",
    "X_val": "2fd825075319693141031ecd6ddf702d2545e28ff85c7be36640babef843e18b",
    "y_val": "9b4f54d9e41d47913f8d850508dd130b33eb5426d46f891a9310e5d72e6d1b01",
    "dep_audit": "4c8b786993580f8cceea59a370e66cefcb92fec6b7604fb5cd61759bee08eb48",
    "X_test": "fd16ecf737802c79ef5cd3c8c9b1259fadcd008fce03f452aa60ee8baf8404d7",
    "y_test": "74db842dc9ad64dec59b11ad893123c7f35da637bc36df39ccc97950aca28282",
    "denoised": "0c85d8e2cc4d96a7f47256c6d8c198ec037d2ae01704c7495cb77fc785cd97d7",
    "meta_test": "4a3589ecdb3b6eed54d5457c6f2d713e9f6afec141bd51ac4ce7dcf9c7a1f784",
    "rnd_test": "8c87b1b96ca6f5f2e8577ae1688a8332b47ca65c6e05b9429e959c03711c6cdd",
    "w8a8_out_codes": "b20c0e3dea308dc43cd145107c4704c41236acd6bd7c30446969d9ef65db8fbc",
    "wiener_taps": "5fb54e25637f9cd61460b61f96babf528b18c568e8137009f065769f48edfcc4",
}

DEV_IMSNR_FP32 = 15.497276
DEV_IMSNR_W8A8 = 15.272157
WIENER_DEV_IMSNR_TARGET = 8.274365794
TFCDIFF_EXPECTED = {
    "SSD": 26.262080,
    "MAD": 0.330701,
    "PRD": 29.900576,
    "CosSim": 0.950419,
    "ImSNR": 14.930849,
    "neg_gain": 11,
}
RAW_SNR_IN = -2.648383
PARAM_LIGHT = 25133
PARAM_TFCDIFF = 4115009
N_TEST = 5012
N_FIT = 25418
WINDOWS_PER_RECORD = 358
N_RECORDS = 14
BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20261227
METRIC_BATCH = 50
N_OPS_MAIN = 51
