"""Rebuild the frozen record-wise split using the public TFCDiff preprocessing."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
COMMIT = "7a397e7a0d990b5a7ee13ff209f128222353a558"


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def validate_sources(upstream):
    for name, expected in json.loads((DATA/"test_hashes.json").read_text()).items():
        path = upstream / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected upstream file: {name}")


def rebuild(upstream):
    validate_sources(upstream)
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    from Data_Preparation import Prepare_QTDatabase, Prepare_NSTDB, data_preparation
    pool, test = [json.loads((DATA/f"{name}_order.json").read_text()) for name in ("pool","test")]
    records = json.loads((DATA/"qt_order.json").read_text())
    if set(records) != set(pool + test):
        raise ValueError("Invalid record order")
    if len(set(records)) != 105:
        raise ValueError("Overlapping record IDs")
    # The upstream glob order depends on the file system. Use the archived order
    # before the random crops so that both the clean and noisy windows align.
    qt = Path("data/QTDatabase.pkl")
    if not qt.exists():
        files = [str(Path("data/qt-database-1.0.0") / (rid+".dat")) for rid in records]
        if not all(Path(f).is_file() for f in files):
            raise FileNotFoundError("Download QTDB and NSTDB first")
        from unittest.mock import patch
        with patch.object(Prepare_QTDatabase.glob, "glob", return_value=files):
            Prepare_QTDatabase.prepare()
    if not Path("data/NoiseBWL.pkl").exists():
        Prepare_NSTDB.prepare()
    with qt.open("rb") as fp:
        segments = pickle.load(fp)
    if set(segments) != set(records):
        raise ValueError("Unexpected QTDB records")
    # Retain the upstream cache and load its windows in the required order.
    from unittest.mock import patch
    def ordered_pickle(fp):
        return {key:segments[key] for key in records} if fp.name.endswith("QTDatabase.pkl") else pickle.load(fp)
    with patch.object(data_preparation, "pickle") as reader:
        reader.load = ordered_pickle
        tensors = data_preparation.Data_Preparation(1)
    x, y, xt, yt = [v.numpy().reshape(-1,3600) for v in tensors]
    rnd = np.load("rnd_train.npy")
    results = {}
    for name, count in (("fit",25418),("cal",320),("val",3580)):
        with (DATA/f"{name}_index.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        indices = np.array([int(row["pool_index"]) for row in rows])
        if len(indices) != count or len(np.unique(indices)) != count:
            raise ValueError(f"Bad {name} index")
        if any(pool[i//358] != row["record"] or i%358 != int(row["local_idx"])
               for i,row in zip(indices,rows)):
            raise ValueError(f"Bad {name} record mapping")
        results[f"X_{name}"] = x[indices]
        results[f"rnd_{name}"] = rnd[indices]
        if name != "cal":
            results[f"y_{name}"] = y[indices]
        if name != "val":
            results[f"{'train' if name=='fit' else 'cal'}_idx_old_fit"] = np.array(
                [int(row["old_fit_index"]) for row in rows], dtype="<i8")
    results.update(X_test=xt, y_test=yt, rnd_test=np.load("rnd_test.npy"))
    hashes = json.loads((DATA/"data_hashes.json").read_text())
    hashes.update(X_test="fd16ecf737802c79ef5cd3c8c9b1259fadcd008fce03f452aa60ee8baf8404d7",
                  y_test="74db842dc9ad64dec59b11ad893123c7f35da637bc36df39ccc97950aca28282")
    for name, arr in results.items():
        key = name.replace("_old_fit","")
        if key in hashes and digest(arr) != hashes[key]:
            raise ValueError(f"Unexpected array digest for {name}: {digest(arr)}")
    for name, arr in results.items():
        np.save(DATA/f"{name}.npy",arr)
    print("B34 data hashes verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream", type=Path)
    rebuild(parser.parse_args().upstream.resolve())
