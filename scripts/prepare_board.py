"""Assemble the board payloads locally from the verified host arrays."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
if __name__ == "__main__":
    ids = json.loads((DATA/"dev40.json").read_text())
    if len(ids)!=40 or len(set(ids))!=40:
        raise ValueError("Expected 40 distinct windows")
    subset = {"X40_fp32":DATA/"X_val.npy", "y40_fp32":DATA/"y_val.npy",
              "in40_codes":DATA/"dev_in_codes.npy", "out40_deploy_codes":DATA/"dev_out_codes.npy",
              "pred40_host":ROOT/"results/w8a8/w8a8_pred.npy"}
    for name,path in subset.items():
        np.save(DATA/f"{name}.npy",np.load(path,mmap_mode="r")[ids])
    for project in ("tfc_b34_consist","tfc_b34_rt"):
        dest = ROOT/"firmware"/project/"main"
        np.load(DATA/"X40_fp32.npy").astype("<f4").tofile(dest/"x40_raw.bin")
        if project.endswith("consist"):
            np.load(DATA/"in40_codes.npy").tofile(dest/"in40_codes.bin")
            np.load(DATA/"out40_deploy_codes.npy").tofile(dest/"c40_out_codes.bin")
    target=DATA/"sel32"
    target.mkdir(exist_ok=True)
    records=json.loads((DATA/"test_order.json").read_text())
    offset=records.index("sel32")*358
    for name,path in (("X",DATA/"X_test.npy"),("y",DATA/"y_test.npy"),
                      ("in_codes",DATA/"w8a8_in_codes.npy"),("out_codes",DATA/"w8a8_out_codes.npy"),
                      ("pred_host",ROOT/"waveforms/B_W8A8_pred.npy")):
        np.save(target/f"{name}_sel32.npy",np.load(path,mmap_mode="r")[offset:offset+358])
    print("Board input files prepared.")
